use crate::defaults::default_config;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OldConfig {
    pub host: String,
    pub port: u16,
}

impl OldConfig {
    pub fn addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

pub fn load_from_pairs(pairs: &[(&str, &str)]) -> OldConfig {
    let mut cfg = default_config();
    for (k, v) in pairs {
        match *k {
            "host" => cfg.host = (*v).to_string(),
            "port" => {
                if let Ok(p) = v.parse() {
                    cfg.port = p;
                }
            }
            _ => {}
        }
    }
    cfg
}
