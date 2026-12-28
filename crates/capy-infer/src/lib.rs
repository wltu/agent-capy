pub mod chat;
pub mod config;
pub mod dflash;
pub mod engine;
pub mod grammar;
pub mod kv_cache;
pub mod kv_store;
pub mod model;
pub mod radix;
pub mod server;
pub mod speculative;

#[cfg(test)]
mod smoke_tests {
    use mlx_rs::Array;

    #[test]
    fn metal_matmul_smoke() {
        let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        let b = Array::from_slice(&[5.0f32, 6.0, 7.0, 8.0], &[2, 2]);
        let c = a.matmul(&b).expect("matmul failed");
        c.eval().expect("eval failed");
        let vals: &[f32] = c.as_slice();
        assert_eq!(vals, &[19.0, 22.0, 43.0, 50.0]);
    }
}
