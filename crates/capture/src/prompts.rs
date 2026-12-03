use std::path::Path;

use serde::Deserialize;

use crate::Error;

/// One line of a prompt set.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prompt {
    /// User message.
    pub prompt: String,
    /// Domain tag, used to stratify train/holdout splits.
    #[serde(default)]
    pub domain: Option<String>,
    /// Reference answer, fed instead of generated text when teacher forcing.
    #[serde(default)]
    pub answer: Option<String>,
}

/// Prompts read from a JSONL file, one object per line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSet {
    /// Prompts in file order.
    pub prompts: Vec<Prompt>,
    /// BLAKE3 of the file bytes, as hex.
    pub hash: String,
}

impl PromptSet {
    /// Reads a prompt set; blank lines are skipped.
    pub fn read(path: &Path) -> Result<Self, Error> {
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::parse(&bytes)
    }

    /// Parses prompt set bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let text = std::str::from_utf8(bytes).map_err(|e| Error::Prompt {
            line: 1 + bytes[..e.valid_up_to()]
                .iter()
                .filter(|&&b| b == b'\n')
                .count(),
            reason: "not UTF-8".into(),
        })?;
        let mut prompts = Vec::new();
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let prompt: Prompt = serde_json::from_str(line).map_err(|e| Error::Prompt {
                line: i + 1,
                reason: e.to_string(),
            })?;
            if prompt.prompt.contains('\0')
                || prompt.answer.as_deref().is_some_and(|a| a.contains('\0'))
            {
                return Err(Error::Prompt {
                    line: i + 1,
                    reason: "text contains a NUL character".into(),
                });
            }
            prompts.push(prompt);
        }
        if prompts.is_empty() {
            return Err(Error::Prompt {
                line: 1,
                reason: "the prompt set is empty".into(),
            });
        }
        Ok(Self {
            prompts,
            hash: blake3::hash(bytes).to_hex().to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_keep_order_domain_and_answer() {
        let set = PromptSet::parse(
            b"{\"prompt\":\"a\",\"domain\":\"code\"}\n\n{\"prompt\":\"b\",\"answer\":\"c\"}\n",
        )
        .unwrap();
        assert_eq!(set.prompts.len(), 2);
        assert_eq!(set.prompts[0].domain.as_deref(), Some("code"));
        assert_eq!(set.prompts[1].answer.as_deref(), Some("c"));
        assert_eq!(set.hash.len(), 64);
    }

    #[test]
    fn errors_name_the_line() {
        let err = PromptSet::parse(b"{\"prompt\":\"a\"}\n{\"text\":\"b\"}\n").unwrap_err();
        assert!(err.to_string().starts_with("prompt set line 2:"), "{err}");
        let err = PromptSet::parse(b"{\"prompt\":\"a\\u0000\"}").unwrap_err();
        assert!(err.to_string().contains("NUL"), "{err}");
        assert!(PromptSet::parse(b"\n").is_err());
    }
}
