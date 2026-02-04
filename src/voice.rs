use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;

use crate::models::talker::Speaker;

const VOICE_METADATA_KEY: &str = "qwen3_tts.voice";
const VOICE_VERSION: u32 = 1;

/// Unified voice representation for all model types.
#[derive(Debug, Clone)]
pub enum Voice {
    /// Preset speaker (CustomVoice models only).
    Preset { speaker: Speaker },
    /// Cloned voice from reference audio (Base models only).
    Cloned(ClonedVoice),
    /// Text-described voice (VoiceDesign models only).
    Designed(DesignedVoice),
}

/// Persistent voice data for voice cloning.
#[derive(Debug, Clone)]
pub struct ClonedVoice {
    pub name: String,
    pub speaker_embedding: Tensor,
    pub ref_codes: Option<Tensor>,
    pub ref_text: Option<String>,
    pub ref_text_ids: Option<Vec<u32>>,
}

/// Text-described voice metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesignedVoice {
    pub name: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum VoiceType {
    Preset,
    Cloned,
    Designed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VoiceMetadata {
    version: u32,
    voice_type: VoiceType,
    name: String,
    speaker: Option<String>,
    description: Option<String>,
    ref_text: Option<String>,
    ref_text_ids: Option<Vec<u32>>,
    has_ref_codes: bool,
}

impl Voice {
    pub fn preset(speaker: Speaker) -> Self {
        Self::Preset { speaker }
    }

    pub fn designed(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self::Designed(DesignedVoice {
            name: name.into(),
            description: description.into(),
        })
    }

    pub fn name(&self) -> &str {
        match self {
            Voice::Preset { speaker } => speaker_label(*speaker),
            Voice::Cloned(voice) => &voice.name,
            Voice::Designed(voice) => &voice.name,
        }
    }

    /// Save the voice to a single-file .voice safetensors archive.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut tensors: Vec<(String, Tensor)> = Vec::new();
        let metadata = match self {
            Voice::Preset { speaker } => VoiceMetadata {
                version: VOICE_VERSION,
                voice_type: VoiceType::Preset,
                name: speaker_label(*speaker).to_string(),
                speaker: Some(speaker_label(*speaker).to_string()),
                description: None,
                ref_text: None,
                ref_text_ids: None,
                has_ref_codes: false,
            },
            Voice::Designed(voice) => VoiceMetadata {
                version: VOICE_VERSION,
                voice_type: VoiceType::Designed,
                name: voice.name.clone(),
                speaker: None,
                description: Some(voice.description.clone()),
                ref_text: None,
                ref_text_ids: None,
                has_ref_codes: false,
            },
            Voice::Cloned(voice) => {
                tensors.push((
                    "speaker_embedding".to_string(),
                    voice.speaker_embedding.clone(),
                ));
                if let Some(ref_codes) = &voice.ref_codes {
                    tensors.push(("ref_codes".to_string(), ref_codes.clone()));
                }
                VoiceMetadata {
                    version: VOICE_VERSION,
                    voice_type: VoiceType::Cloned,
                    name: voice.name.clone(),
                    speaker: None,
                    description: None,
                    ref_text: voice.ref_text.clone(),
                    ref_text_ids: voice.ref_text_ids.clone(),
                    has_ref_codes: voice.ref_codes.is_some(),
                }
            }
        };

        let metadata_json = serde_json::to_string(&metadata)?;
        let mut data_info = HashMap::new();
        data_info.insert(VOICE_METADATA_KEY.to_string(), metadata_json);

        safetensors::serialize_to_file(tensors, Some(data_info), path.as_ref())
            .context("Failed to save voice file")?;
        Ok(())
    }

    /// Load a voice from a .voice safetensors archive.
    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let path = path.as_ref();
        let data = std::fs::read(path)
            .with_context(|| format!("Failed to read voice file at {}", path.display()))?;
        let (_header_len, header) = safetensors::SafeTensors::read_metadata(&data)
            .with_context(|| format!("Failed to parse voice header at {}", path.display()))?;
        let metadata = header
            .metadata()
            .as_ref()
            .and_then(|map| map.get(VOICE_METADATA_KEY))
            .context("Voice metadata not found in safetensors header")?;
        let metadata: VoiceMetadata =
            serde_json::from_str(metadata).context("Failed to parse voice metadata JSON")?;

        if metadata.version != VOICE_VERSION {
            anyhow::bail!(
                "Unsupported voice file version {} (expected {})",
                metadata.version,
                VOICE_VERSION
            );
        }

        let tensors = candle_core::safetensors::SliceSafetensors::new(&data)
            .context("Failed to open safetensors for voice data")?;

        let voice = match metadata.voice_type {
            VoiceType::Preset => {
                let speaker = metadata
                    .speaker
                    .as_deref()
                    .context("Preset voice is missing speaker metadata")?;
                let speaker = Speaker::from_str(speaker)?;
                Voice::Preset { speaker }
            }
            VoiceType::Designed => {
                let description = metadata
                    .description
                    .context("Designed voice is missing description")?;
                Voice::Designed(DesignedVoice {
                    name: metadata.name,
                    description,
                })
            }
            VoiceType::Cloned => {
                let speaker_embedding = tensors
                    .load("speaker_embedding", device)
                    .context("Missing speaker_embedding tensor in voice file")?;
                let ref_codes = if metadata.has_ref_codes {
                    Some(
                        tensors
                            .load("ref_codes", device)
                            .context("Missing ref_codes tensor in voice file")?,
                    )
                } else {
                    None
                };
                if ref_codes.is_some()
                    && metadata.ref_text.is_none()
                    && metadata.ref_text_ids.is_none()
                {
                    anyhow::bail!("Voice file includes ref_codes but no ref_text or ref_text_ids");
                }
                Voice::Cloned(ClonedVoice {
                    name: metadata.name,
                    speaker_embedding,
                    ref_codes,
                    ref_text: metadata.ref_text,
                    ref_text_ids: metadata.ref_text_ids,
                })
            }
        };

        Ok(voice)
    }
}

impl From<Speaker> for Voice {
    fn from(speaker: Speaker) -> Self {
        Voice::Preset { speaker }
    }
}

fn speaker_label(speaker: Speaker) -> &'static str {
    match speaker {
        Speaker::Serena => "serena",
        Speaker::Vivian => "vivian",
        Speaker::UncleFu => "uncle_fu",
        Speaker::Ryan => "ryan",
        Speaker::Aiden => "aiden",
        Speaker::OnoAnna => "ono_anna",
        Speaker::Sohee => "sohee",
        Speaker::Eric => "eric",
        Speaker::Dylan => "dylan",
    }
}
