//! Spike: ONNX model inference via ort crate
//!
//! Loads an exported all-MiniLM-L6-v2 ONNX model, tokenizes a test sentence,
//! runs inference, applies mean pooling + L2 normalization, and compares the
//! resulting embedding against reference values from the Python export script.

use ndarray::Array2;
use ort::value::TensorRef;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let project_root = env!("CARGO_MANIFEST_DIR");
    let model_path = format!("{}/tmp/test_model.onnx", project_root);
    let tokenizer_path = format!("{}/tmp/tokenizer.json", project_root);
    let reference_path = format!("{}/tmp/reference.json", project_root);

    // Check files exist
    for path in [&model_path, &tokenizer_path, &reference_path] {
        if !Path::new(path).exists() {
            eprintln!("Missing file: {}", path);
            eprintln!("Run `python3 tmp/export_model.py` first to generate test artifacts.");
            std::process::exit(1);
        }
    }

    // Load reference values from Python
    let ref_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&reference_path)?)?;
    let ref_embedding: Vec<f64> = ref_json["embedding_first_10"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let expected_dim = ref_json["embedding_dim"].as_u64().unwrap() as usize;
    let test_sentence = ref_json["sentence"].as_str().unwrap();

    println!("=== ONNX Inference Spike ===");
    println!("Model: {}", model_path);
    println!("Test sentence: \"{}\"", test_sentence);
    println!("Expected dimension: {}", expected_dim);

    // Step 1: Tokenize using HuggingFace tokenizers crate
    println!("\n--- Tokenization ---");
    let mut tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| format!("Failed to load tokenizer: {}", e))?;

    // Disable padding/truncation - we don't need it for single-sentence inference
    tokenizer.with_padding(None);
    tokenizer.with_truncation(None).ok();

    let encoding = tokenizer
        .encode(test_sentence, true)
        .map_err(|e| format!("Failed to encode: {}", e))?;

    let token_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
    let attention_mask: Vec<i64> = encoding
        .get_attention_mask()
        .iter()
        .map(|&m| m as i64)
        .collect();
    let token_type_ids: Vec<i64> = encoding
        .get_type_ids()
        .iter()
        .map(|&t| t as i64)
        .collect();
    let seq_len = token_ids.len();

    println!("Token IDs: {:?}", token_ids);
    println!("Attention mask: {:?}", attention_mask);
    println!("Token type IDs: {:?}", token_type_ids);

    // Verify token IDs match Python reference
    let ref_token_ids: Vec<i64> = ref_json["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(
        token_ids, ref_token_ids,
        "Token IDs don't match Python reference!"
    );
    println!("Token IDs match Python reference.");

    // Step 2: Create input tensors as ndarray (batch_size=1, seq_len)
    let input_ids = Array2::from_shape_vec((1, seq_len), token_ids)?;
    let attn_mask = Array2::from_shape_vec((1, seq_len), attention_mask.clone())?;
    let type_ids = Array2::from_shape_vec((1, seq_len), token_type_ids)?;

    // Step 3: Load ONNX model and run inference
    println!("\n--- ONNX Inference ---");
    let mut session = ort::session::Session::builder()?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)?
        .with_intra_threads(1)?
        .commit_from_file(&model_path)?;

    // Print model inputs/outputs for debugging
    for input in session.inputs() {
        println!("Model input: {} - {:?}", input.name(), input.dtype());
    }
    for output in session.outputs() {
        println!("Model output: {} - {:?}", output.name(), output.dtype());
    }

    let input_ids_tensor = TensorRef::from_array_view(input_ids.view())?;
    let attn_mask_tensor = TensorRef::from_array_view(attn_mask.view())?;
    let type_ids_tensor = TensorRef::from_array_view(type_ids.view())?;

    let outputs = session.run(ort::inputs![
        "input_ids" => input_ids_tensor,
        "attention_mask" => attn_mask_tensor,
        "token_type_ids" => type_ids_tensor
    ])?;

    // Extract last_hidden_state: shape (1, seq_len, hidden_dim)
    let hidden_state = outputs["last_hidden_state"].try_extract_array::<f32>()?;
    let hidden_shape = hidden_state.shape().to_vec();
    println!(
        "Hidden state shape: [{}, {}, {}]",
        hidden_shape[0], hidden_shape[1], hidden_shape[2]
    );
    let hidden_dim = hidden_shape[2];
    assert_eq!(
        hidden_dim, expected_dim,
        "Hidden dim {} != expected {}",
        hidden_dim, expected_dim
    );

    // Step 4: Mean pooling over token positions (using attention mask)
    println!("\n--- Mean Pooling ---");

    // Do mean pooling manually to avoid ndarray broadcasting issues
    let mut sum_embedding = vec![0.0f32; hidden_dim];
    let mut mask_sum = 0.0f32;

    for t in 0..seq_len {
        let m = attention_mask[t] as f32;
        mask_sum += m;
        for d in 0..hidden_dim {
            sum_embedding[d] += hidden_state[[0, t, d]] * m;
        }
    }

    let mask_sum = mask_sum.max(1e-9);
    let mean_embedding: Vec<f32> = sum_embedding.iter().map(|&v| v / mask_sum).collect();

    // Step 5: L2 normalize
    let norm: f32 = mean_embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
    let normalized: Vec<f32> = mean_embedding.iter().map(|x| x / norm).collect();

    println!("Embedding dimension: {}", normalized.len());
    println!("First 10 values:");
    for (i, &v) in normalized.iter().take(10).enumerate() {
        println!("  [{}] {:.8}", i, v);
    }

    // Step 6: Compare with Python reference
    println!("\n--- Comparison with Python ---");
    let mut max_diff: f64 = 0.0;
    for (i, (&rust_val, &py_val)) in normalized
        .iter()
        .take(10)
        .zip(ref_embedding.iter())
        .enumerate()
    {
        let diff = (rust_val as f64 - py_val).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        let status = if diff < 1e-5 { "OK" } else { "MISMATCH" };
        println!(
            "  [{}] Rust={:.8} Python={:.8} diff={:.2e} {}",
            i, rust_val, py_val, diff, status
        );
    }

    println!("\nMax difference: {:.2e}", max_diff);
    if max_diff < 1e-5 {
        println!("PASS: Rust ONNX inference matches Python within tolerance (1e-5)");
    } else if max_diff < 1e-4 {
        println!(
            "WARN: Difference slightly above 1e-5 but within 1e-4 - acceptable for f32"
        );
    } else {
        println!("FAIL: Results differ too much from Python reference");
        std::process::exit(1);
    }

    println!("\n=== Spike Complete ===");
    Ok(())
}
