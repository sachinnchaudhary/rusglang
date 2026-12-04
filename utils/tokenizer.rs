use std::path::Path;  
use tokenizers::Tokenizer as HfTokenizer;

use crate::Result;

/// tokenizers returns a boxed error; turn it into ours.
fn tk<T>(r: tokenizers::Result<T>) -> Result<T> {
    r.map_err(anyhow::Error::msg)
}


#[derive(Debug, Clone, PartialEq, Eq)] 
pub struct ChatMessage {
    pub role: String,  
    pub content: String,  
}

impl ChatMessage {
    pub fn new(role: &str, content: &str) -> Self {  
        Self {
            role: role.to_string(),  
            content: content.to_string(),  
        }
    }
}


pub struct Tokenizer { 
    inner: HfTokenizer,  
    eos_token_ids: Vec<u32>,  
    chatml: bool,  
}

impl Tokenizer {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();  
        let inner = tk(HfTokenizer::from_file(dir.join("tokenizer.json")))?;
    let mut eos_token_ids = Vec::new();  
    for file in ["generation_config.json", "config.json"] {
        if let Some(json) = read_json(&dir.join(file)) {
            eos_token_ids = parse_eos(json.get("eos_token_id"));  
            if !eos_token_ids.is_empty() {
                break;  
            }
        }
    }
    let chatml = read_json(&dir.join("tokenizer_config.json")).and_then(|j|
    { j.get("chat_template").and_then(|t| t.as_str()).map(String::from)}
    ).is_some_and(|t| t.contains("<|im_start|>"));  
    Ok(Self {
        inner, 
        eos_token_ids, 
        chatml,  
    })
    }

    /// True when the model's chat template is ChatML (`<|im_start|>`), which is
    /// the only format `apply_chat_template` knows how to render.
    pub fn is_chatml(&self) -> bool {
        self.chatml
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    pub fn is_eos(&self, id:u32) -> bool {
        self.eos_token_ids.contains(&id)
    }
    
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)  
    }
    
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = tk(self.inner.encode(text, false))?;
        Ok(enc.get_ids().to_vec())
    }
    
    pub fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Vec<u32>>> {
        let encs = tk(self.inner.encode_batch(texts.to_vec(), false))?;
        Ok(encs.iter().map(|e| e.get_ids().to_vec()).collect())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        tk(self.inner.decode(ids, true))
    }
    
    pub fn apply_chat_template(&self, messages: &[ChatMessage], add_generation_prompt: bool, enable_thinking: bool) -> Result<String> {
        if !self.chatml {
            anyhow::bail!("apply_chat_template: tokenizer_config.json has no ChatML chat_template");
        }
        let mut out = String::new();  
        for m in messages { 
           out.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
                m.role, m.content
           )); 
        }
        if add_generation_prompt {
             out.push_str("<|im_start|>assistant\n");
            if !enable_thinking {
                out.push_str("<think>\n\n</think>\n\n");
            }
        }
        Ok(out)
    } 
    pub fn decode_step(&self, st: &mut DecodeState, id: u32) -> Result<String> {
     st.ids.push(id);  
     let prefix = self.decode(&st.ids[st.prefix_offset..st.read_offset])?;  
     let full = self.decode(&st.ids[st.prefix_offset..])?;  
     
     if full.len() <= prefix.len() || full.ends_with('\u{FFFD}') {
        return Ok(String::new());  
     }
     let Some(new_text) =full.get(prefix.len()..) else {
        return Ok(String::new());
     };  
     let new_text = new_text.to_string();  
     st.prefix_offset = st.read_offset;  
     st.read_offset = st.ids.len();  
     Ok(new_text)
  }

}

#[derive(Debug, Default, Clone)]  
pub struct DecodeState {
    ids: Vec<u32>,  
    prefix_offset: usize, 
    read_offset: usize,  
}

fn read_json(path: &Path) -> Option<serde_json::Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()  
}

fn parse_eos(v: Option<&serde_json::Value>) -> Vec<u32> {
    match v {
        Some(serde_json::Value::Number(n)) => {
            n.as_u64().map(|x| vec![x as u32]).unwrap_or_default()
        }
        Some(serde_json::Value::Array(a)) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
        _ => Vec::new(),  
    }
}



