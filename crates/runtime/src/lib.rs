//! Keeps experts resident across VRAM, RAM and SSD for an inference engine.
//!
//! This version keeps experts in host memory. Each MoE layer owns a run of
//! equal slots, one expert each, managed by a [`hotset_sim::Cache`] or
//! filled once with pinned experts. Experts that are not resident are read
//! from an expert pack with direct I/O, several at a time, through a
//! [`hotset_hw::Reader`]. A miss the policy does not admit is read into a
//! staging slot after the others and stays valid until the next request.
//! Slots and staging form one strided array per layer ([`Runtime::slots`]),
//! so an engine can compute on it in place with slot indices as expert ids.
//! [`Runtime::prefetch`] reads predicted experts on a second thread into
//! the kept staging units of that array while the engine computes.

mod ahead;

use std::path::{Path, PathBuf};
use std::time::Instant;

use hotset_hw::{ALIGN, Backend, Job, Reader, Region, Tier};
use hotset_model::ModelLayout;
use hotset_pack::Pack;
use hotset_sim::{Cache, Policy, Semantics};

/// How a [`Runtime`] reads.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// The I/O backend; pick it from the probe's curves.
    pub backend: Backend,
    /// Most reads in flight at once: threads, or queue entries.
    pub depth: usize,
    /// Staging units a layer keeps backed by memory once the next request
    /// starts; the rest go back to the system. The model's top-k keeps
    /// decode steps from committing or releasing memory, while a prompt
    /// batch's staging does not stay resident. The default, `usize::MAX`,
    /// keeps every staging unit. Reads ahead go to these units, so at most
    /// this many per layer.
    pub staging: usize,
}

impl Config {
    /// Reads at `depth` through the usable backend whose curve on `tier`
    /// is fastest for `block`-byte reads; threads when none has a curve.
    pub fn fastest(tier: &Tier, path: &Path, block: u64, depth: usize) -> Self {
        let measured = tier.backends();
        let qd = u32::try_from(depth).unwrap_or(u32::MAX);
        let backend = Backend::usable(path)
            .into_iter()
            .filter(|b| measured.contains(b))
            .map(|b| (b, tier.with_backend(b).gbps_at(block, qd)))
            .max_by(|x, y| x.1.total_cmp(&y.1))
            .map_or(Backend::Threads, |(b, _)| b);
        Self {
            backend,
            depth,
            ..Self::default()
        }
    }
}

/// The backend [`Config::fastest`] picks on `tier` for reads of `model`'s
/// largest expert from the pack at `path`.
pub fn fastest_backend(model: &ModelLayout, tier: &Tier, path: &Path, depth: usize) -> Backend {
    let block = model
        .moe_layers
        .iter()
        .map(hotset_model::MoeLayer::expert_bytes)
        .max()
        .unwrap_or(0);
    Config::fastest(tier, path, block, depth).backend
}

impl Default for Config {
    fn default() -> Self {
        Self {
            backend: Backend::Threads,
            depth: 16,
            staging: usize::MAX,
        }
    }
}

/// Where the slots of one MoE layer live.
///
/// Every slice [`Runtime::request`] returns starts at a slot, so its index
/// is its distance from `base` over `stride`. Only the slots of resident
/// and staged experts hold expert bytes.
#[derive(Debug, Clone, Copy)]
pub struct Slots {
    /// Address of slot 0.
    pub base: *const u8,
    /// Bytes from one slot to the next.
    pub stride: usize,
    /// Slot count, staging and read-ahead units included.
    pub count: usize,
}

/// Requests, hits and read time of one MoE layer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LayerStats {
    /// Expert requests.
    pub requests: u64,
    /// Requests served from a slot without a read.
    pub hits: u64,
    /// Requests for experts that were not resident.
    pub misses: u64,
    /// Bytes read from the pack, reads ahead and alignment padding
    /// included.
    pub bytes_read: u64,
    /// Wall-clock seconds spent in reads for misses, handing them to the
    /// backend and waiting for the last included.
    pub read_seconds: f64,
    /// Experts read ahead by [`Runtime::prefetch`].
    pub read_ahead: u64,
    /// Misses served from a read ahead instead of a read.
    pub read_ahead_used: u64,
    /// Seconds a request or a prefetch waited for a read ahead to finish.
    pub ahead_wait_seconds: f64,
}

/// Why a runtime could not open or serve a request.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The pack could not be opened or parsed.
    #[error(transparent)]
    Pack(#[from] hotset_pack::Error),
    /// The policy cannot run online.
    #[error(transparent)]
    Policy(#[from] hotset_sim::Error),
    /// The pack could not be opened for direct reads.
    #[error("opening {path} for direct reads: {source}")]
    Open {
        /// The pack file.
        path: PathBuf,
        /// The cause.
        source: std::io::Error,
    },
    /// A read from the pack failed.
    #[error("reading block {block}, expert {expert} from {path}: {source}")]
    Read {
        /// The pack file.
        path: PathBuf,
        /// MoE block index.
        block: u32,
        /// Expert id.
        expert: u32,
        /// The cause.
        source: std::io::Error,
    },
    /// The pack was written from another model.
    #[error("{} was written from another model", .0.display())]
    OtherModel(PathBuf),
    /// Slots or pins do not fit the pack.
    #[error("{0}")]
    Setup(String),
    /// Address space or memory for slots was refused.
    #[error("reserving or committing memory for expert slots: {0}")]
    Memory(std::io::Error),
    /// The layer index is not below the pack's MoE layer count.
    #[error("layer {layer} is out of range; the pack has {layers} MoE layers")]
    Layer {
        /// The requested layer.
        layer: usize,
        /// MoE layers in the pack.
        layers: usize,
    },
    /// An expert id is not below the layer's expert count.
    #[error("expert {expert} is out of range; layer {layer} has {experts} experts")]
    Expert {
        /// The layer.
        layer: usize,
        /// The requested id.
        expert: u32,
        /// Experts in the layer.
        experts: usize,
    },
    /// An earlier read failed after the policy had admitted its expert.
    #[error("an earlier read failed, so a slot may hold stale bytes; open the runtime again")]
    Poisoned,
    /// An expert appears twice in one request.
    #[error("expert {expert} appears twice in one request for layer {layer}")]
    Repeated {
        /// The layer.
        layer: usize,
        /// The repeated id.
        expert: u32,
    },
}

/// Expert residency for one pack: slots per layer and direct reads.
pub struct Runtime {
    /// Declared before `layers`: it drops first and joins its thread, which
    /// may still write into their units.
    worker: Option<ahead::Worker>,
    /// Layer whose read ahead is in flight, and its expert count.
    in_flight: Option<(usize, usize)>,
    path: PathBuf,
    pack: Pack,
    reader: Reader,
    backend: Backend,
    depth: usize,
    layers: Vec<Layer>,
    stats: Vec<LayerStats>,
    /// Layer of the previous request.
    last: Option<usize>,
    /// Set by a failed read: the cache counts its experts resident, but
    /// their slots were not filled.
    poisoned: bool,
}

struct Layer {
    /// Expert bytes, padding excluded.
    len: usize,
    /// Expert bytes rounded up to the pack alignment; the read length.
    stride: usize,
    cache: Option<Cache>,
    /// Cache or pin slots and [`Config::staging`] kept units first, more
    /// staging after them. Slots stay committed from open, kept units once
    /// used; the units after them are committed as a request needs them
    /// and released when the next request starts.
    units: Region,
    /// Role of each slot and kept unit. A read ahead goes to a kept unit,
    /// and one that is admitted trades it for its slot, so the two mix.
    role: Vec<Role>,
    /// Slot of each resident expert.
    slot_of: Vec<Option<usize>>,
    /// Slots no expert has been admitted to yet.
    free: Vec<usize>,
}

/// What a slot or kept unit is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// A cache or pin slot; `slot_of` names its expert.
    Slot,
    /// A kept staging unit that holds nothing live.
    Kept,
    /// A kept unit holding an expert the layer's last request staged.
    Staged,
    /// A kept unit holding an expert read ahead and not yet requested.
    Ahead(u32),
}

impl Layer {
    /// Kept units, whatever they hold.
    fn kept(&self) -> usize {
        self.role.iter().filter(|&&r| r != Role::Slot).count()
    }

    /// Drops what the layer's reads ahead hold.
    fn forget_ahead(&mut self) {
        for r in &mut self.role {
            if let Role::Ahead(_) = r {
                *r = Role::Kept;
            }
        }
    }
}

impl Runtime {
    /// Opens the pack at `path` with `slots[l]` slots for MoE layer `l`.
    ///
    /// `Policy::Static` pins are read into their slots before this returns;
    /// cache policies start empty and fetch every miss. MIN is refused.
    pub fn open(
        path: &Path,
        policy: Policy<'_>,
        slots: &[usize],
        config: Config,
    ) -> Result<Self, Error> {
        Self::with_pack(Pack::open(path)?, path, policy, slots, config)
    }

    /// Opens the pack at `path`, refusing one written from another model
    /// than `model`, and keeps the model's widest top-k staged so decode
    /// steps neither commit nor release memory.
    pub fn open_model(
        model: &ModelLayout,
        path: &Path,
        policy: Policy<'_>,
        slots: &[usize],
        backend: Backend,
        depth: usize,
    ) -> Result<Self, Error> {
        let pack = Pack::open(path)?;
        if pack.fingerprint != model.fingerprint {
            return Err(Error::OtherModel(path.to_owned()));
        }
        let staging = model
            .moe_layers
            .iter()
            .map(|l| l.top_k as usize)
            .max()
            .unwrap_or(0);
        let config = Config {
            backend,
            depth,
            staging,
        };
        Self::with_pack(pack, path, policy, slots, config)
    }

    fn with_pack(
        pack: Pack,
        path: &Path,
        policy: Policy<'_>,
        slots: &[usize],
        config: Config,
    ) -> Result<Self, Error> {
        let alignment = pack.alignment as usize;
        if !alignment.is_multiple_of(ALIGN) {
            return Err(Error::Setup(format!(
                "the pack is aligned to {alignment} bytes; direct reads need {ALIGN}, so \
                 rewrite it with `hotset pack --alignment {ALIGN}`"
            )));
        }
        if slots.len() != pack.layers.len() {
            return Err(Error::Setup(format!(
                "{} slot counts for a pack of {} MoE layers",
                slots.len(),
                pack.layers.len()
            )));
        }
        if let Policy::Static(pins) = policy {
            if pins.len() != slots.len() {
                return Err(Error::Setup(format!(
                    "pins for {} layers and a pack of {} MoE layers",
                    pins.len(),
                    slots.len()
                )));
            }
        }
        let reader =
            Reader::open(path, config.backend, config.depth).map_err(|source| Error::Open {
                path: path.to_owned(),
                source,
            })?;
        let mut layers = Vec::with_capacity(slots.len());
        for (l, (layer, &n)) in pack.layers.iter().zip(slots).enumerate() {
            let len = usize::try_from(layer.expert_bytes()).expect("an expert fits in memory");
            let stride = len.next_multiple_of(alignment);
            let experts = layer.experts.len();
            let kept = config.staging.min(experts);
            let mut units = Region::reserve(n + experts, stride).map_err(Error::Memory)?;
            for slot in 0..n {
                units.commit(slot).map_err(Error::Memory)?;
            }
            let cache = match policy {
                Policy::Static(pins) => {
                    let pinned = pins[l].len();
                    if pinned > n {
                        return Err(Error::Setup(format!(
                            "layer {l} pins {pinned} experts into {n} slots"
                        )));
                    }
                    None
                }
                _ => Some(Cache::new(experts, n, policy, Semantics::Fetch)?),
            };
            let mut role = vec![Role::Slot; n];
            role.resize(n + kept, Role::Kept);
            layers.push(Layer {
                len,
                stride,
                cache,
                units,
                role,
                slot_of: vec![None; experts],
                free: (0..n).rev().collect(),
            });
        }
        let mut runtime = Self {
            worker: None,
            in_flight: None,
            backend: config.backend,
            depth: config.depth,
            path: path.to_owned(),
            stats: vec![LayerStats::default(); layers.len()],
            pack,
            reader,
            layers,
            last: None,
            poisoned: false,
        };
        if let Policy::Static(pins) = policy {
            runtime.load_pins(pins)?;
        }
        Ok(runtime)
    }

    /// The pack's header and index.
    pub fn pack(&self) -> &Pack {
        &self.pack
    }

    /// The slot array of MoE layer `layer`, fixed from open.
    pub fn slots(&self, layer: usize) -> Slots {
        let units = &self.layers[layer].units;
        Slots {
            base: units.as_ptr(),
            stride: units.unit(),
            count: units.len(),
        }
    }

    /// Bytes of slots and staging backed by memory.
    pub fn resident_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| (l.units.committed() * l.units.unit()) as u64)
            .sum()
    }

    /// Bytes of slots and kept staging units: what decode keeps committed
    /// once every layer has run.
    pub fn kept_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| (l.role.len() * l.units.unit()) as u64)
            .sum()
    }

    /// Counters per MoE layer since [`Runtime::open`]; pin loading excluded.
    pub fn stats(&self) -> &[LayerStats] {
        &self.stats
    }

    /// Makes the distinct experts `ids` of MoE layer `layer` resident and
    /// returns their bytes, padding excluded, in the order of `ids`.
    ///
    /// Misses are read before this returns, or taken from a read ahead of
    /// this layer. The slices stay valid until the next request. After a
    /// failed read every request fails with [`Error::Poisoned`].
    pub fn request(&mut self, layer: usize, ids: &[u32]) -> Result<Vec<&[u8]>, Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        self.check(layer, ids)?;
        self.settle();
        // The previous request's staged bytes are dead now, so a prompt
        // batch's staging is resident in one layer at a time.
        if let Some(prev) = self.last.replace(layer) {
            let l = &mut self.layers[prev];
            for unit in l.role.len()..l.units.len() {
                l.units.decommit(unit).map_err(Error::Memory)?;
            }
        }
        let l = &mut self.layers[layer];
        let missed: Vec<u32> = match &mut l.cache {
            Some(cache) => {
                let missed = cache.step(ids).to_vec();
                for &(id, victim) in cache.admitted() {
                    let slot = match victim {
                        Some(v) => l.slot_of[v as usize].take().expect("victims are resident"),
                        None => l
                            .free
                            .pop()
                            .expect("a cache without a victim has a free slot"),
                    };
                    l.slot_of[id as usize] = Some(slot);
                }
                missed
            }
            None => ids
                .iter()
                .copied()
                .filter(|&id| l.slot_of[id as usize].is_none())
                .collect(),
        };
        // A read ahead becomes its expert's slot, trading its kept unit for
        // the slot, or stays staged where it is. The last request's staged
        // experts and wrong guesses are dropped; their units stay kept.
        let mut ahead = vec![None; l.slot_of.len()];
        for (unit, r) in l.role.iter_mut().enumerate() {
            if let Role::Ahead(id) = *r {
                ahead[id as usize] = Some(unit);
            }
            if *r != Role::Slot {
                *r = Role::Kept;
            }
        }
        let mut staged = vec![None; l.slot_of.len()];
        let mut rest = Vec::with_capacity(missed.len());
        for &id in &missed {
            let Some(early) = ahead[id as usize] else {
                rest.push(id);
                continue;
            };
            match l.slot_of[id as usize] {
                Some(slot) => {
                    l.slot_of[id as usize] = Some(early);
                    l.role[early] = Role::Slot;
                    l.role[slot] = Role::Kept;
                }
                None => {
                    l.role[early] = Role::Staged;
                    staged[id as usize] = Some(early);
                }
            }
        }
        // The other misses go to their slot, or to an idle kept unit, then to
        // the units after the kept ones.
        let mut spare = (0..l.role.len())
            .filter(|&u| l.role[u] == Role::Kept)
            .chain(l.role.len()..l.units.len())
            .collect::<Vec<_>>()
            .into_iter();
        let mut targets = Vec::with_capacity(rest.len());
        for &id in &rest {
            let unit = match l.slot_of[id as usize] {
                Some(slot) => slot,
                None => {
                    let unit = spare.next().expect("a request stages at most every expert");
                    if let Err(e) = l.units.commit(unit) {
                        // The cache already counts its admitted misses resident.
                        self.poisoned = true;
                        return Err(Error::Memory(e));
                    }
                    if let Some(r) = l.role.get_mut(unit) {
                        *r = Role::Staged;
                    }
                    staged[id as usize] = Some(unit);
                    unit
                }
            };
            targets.push((id, unit));
        }
        let stats = &mut self.stats[layer];
        stats.requests += ids.len() as u64;
        stats.misses += missed.len() as u64;
        stats.hits += (ids.len() - missed.len()) as u64;
        stats.read_ahead_used += (missed.len() - targets.len()) as u64;
        self.read(layer, &targets)?;
        let l = &self.layers[layer];
        Ok(ids
            .iter()
            .map(|&id| {
                let unit = l.slot_of[id as usize].or(staged[id as usize]);
                let unit = unit.expect("every requested expert was resident or read");
                &l.units.get(unit).expect("slots and staging are committed")[..l.len]
            })
            .collect())
    }

    /// Starts reading those experts `ids` of `layer` that are not resident,
    /// at most [`Config::staging`] of them, and returns before they arrive.
    ///
    /// The next request for `layer` takes them instead of reading; a
    /// request for any layer first waits for them. A failed read ahead only
    /// loses what it read.
    pub fn prefetch(&mut self, layer: usize, ids: &[u32]) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        self.check(layer, ids)?;
        self.settle();
        if self.worker.is_none() {
            // A batch holds at most the kept units of one layer.
            let kept = self.layers.iter().map(Layer::kept).max().unwrap_or(1);
            let depth = self.depth.min(kept.max(1));
            let worker = ahead::Worker::spawn(&self.path, self.backend, depth);
            self.worker = Some(worker.map_err(|source| Error::Open {
                path: self.path.clone(),
                source,
            })?);
        }
        let l = &mut self.layers[layer];
        l.forget_ahead();
        // The last request's staged experts are still being computed on;
        // an older request's are dead.
        let serving = self.last == Some(layer);
        let units: Vec<usize> = (0..l.role.len())
            .filter(|&u| match l.role[u] {
                Role::Kept => true,
                Role::Staged => !serving,
                Role::Slot | Role::Ahead(_) => false,
            })
            .collect();
        let wanted: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| l.slot_of[id as usize].is_none())
            .take(units.len())
            .collect();
        let mut targets = Vec::with_capacity(wanted.len());
        for (&id, &unit) in wanted.iter().zip(&units) {
            l.units.commit(unit).map_err(Error::Memory)?;
            targets.push(ahead::Target {
                offset: self.pack.layers[layer].experts[id as usize].offset,
                unit: l.units.unit_ptr(unit).expect("just committed"),
                len: l.stride,
            });
        }
        let n = targets.len();
        if n == 0 {
            return Ok(());
        }
        let worker = self.worker.as_mut().expect("spawned above");
        // SAFETY: the units are committed kept units of `layer` that no
        // served slice points into. Until `settle` runs nothing touches
        // them: every request and prefetch settles first, kept units are
        // never decommitted, and `worker` drops before `layers`.
        if !unsafe { worker.submit(targets) } {
            return Ok(());
        }
        for (&id, &unit) in wanted.iter().zip(&units) {
            l.role[unit] = Role::Ahead(id);
        }
        // Counted now so stats show the batch in flight; a failure takes it back.
        let stats = &mut self.stats[layer];
        stats.read_ahead += n as u64;
        stats.bytes_read += (n * l.stride) as u64;
        self.in_flight = Some((layer, n));
        Ok(())
    }

    /// Waits for the read ahead in flight and forgets it if it failed.
    fn settle(&mut self) {
        let Some((layer, n)) = self.in_flight.take() else {
            return;
        };
        let start = Instant::now();
        let read = self.worker.as_mut().is_some_and(ahead::Worker::settle);
        let stats = &mut self.stats[layer];
        stats.ahead_wait_seconds += start.elapsed().as_secs_f64();
        if !read {
            stats.read_ahead -= n as u64;
            stats.bytes_read -= (n * self.layers[layer].stride) as u64;
            self.layers[layer].forget_ahead();
        }
    }

    /// Reads each layer's pins into slots; the stats start after this.
    fn load_pins(&mut self, pins: &[Vec<u16>]) -> Result<(), Error> {
        for (l, ids) in pins.iter().enumerate() {
            let ids: Vec<u32> = ids.iter().map(|&e| u32::from(e)).collect();
            self.check(l, &ids)?;
            let layer = &mut self.layers[l];
            let targets: Vec<_> = ids
                .iter()
                .map(|&id| {
                    let slot = layer.free.pop().expect("pins fit the slots");
                    layer.slot_of[id as usize] = Some(slot);
                    (id, slot)
                })
                .collect();
            self.read(l, &targets)?;
        }
        self.stats.fill(LayerStats::default());
        Ok(())
    }

    /// Validates a request without changing state.
    fn check(&self, layer: usize, ids: &[u32]) -> Result<(), Error> {
        let layers = self.layers.len();
        let experts = self
            .layers
            .get(layer)
            .ok_or(Error::Layer { layer, layers })?
            .slot_of
            .len();
        for (i, &expert) in ids.iter().enumerate() {
            if expert as usize >= experts {
                return Err(Error::Expert {
                    layer,
                    expert,
                    experts,
                });
            }
            // Requests are top-k unions, a few hundred ids at most.
            if ids[..i].contains(&expert) {
                return Err(Error::Repeated { layer, expert });
            }
        }
        Ok(())
    }

    /// Reads each `(id, unit)` of `layer` from the pack, in parallel when
    /// there is more than one.
    fn read(&mut self, layer: usize, targets: &[(u32, usize)]) -> Result<(), Error> {
        if targets.is_empty() {
            return Ok(());
        }
        let l = &mut self.layers[layer];
        let p = &self.pack.layers[layer];
        let stride = l.stride;
        let mut units = l.units.units_mut();
        let mut jobs: Vec<Job<'_>> = targets
            .iter()
            .map(|&(id, unit)| {
                let buf = units[unit]
                    .take()
                    .expect("each target is read once, committed");
                (p.experts[id as usize].offset, &mut buf[..stride])
            })
            .collect();
        let start = Instant::now();
        let failed = self.reader.read(&mut jobs);
        let seconds = start.elapsed().as_secs_f64();
        if failed.is_err() {
            self.poisoned = true;
        }
        failed.map_err(|(i, source)| Error::Read {
            path: self.path.clone(),
            block: p.block,
            expert: targets[i].0,
            source,
        })?;
        let stats = &mut self.stats[layer];
        stats.bytes_read += (targets.len() * stride) as u64;
        stats.read_seconds += seconds;
        Ok(())
    }
}
