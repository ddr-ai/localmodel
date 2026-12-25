# LocalModel AI — On-Device Hugging Face LLM Studio for iPhone 14 Pro Max (iOS 27.0.1)

**LocalModel AI** is a native Swift 6 + Metal (`llama.cpp` v1.2 / `LlamaSwift`) iOS application built for **iPhone 14 Pro Max (A16 Bionic, 6 GB unified RAM, iOS 27.0.1)**. It connects directly to **Hugging Face Hub**, lets you download and run any `.gguf` AI model 100% locally on your iPhone GPU, automatically configures anti-repetition and anti-hallucination parameters, switches into a **Production-Ready Complete Code** profile for coding tasks, allocates the **maximum safe token budget** for each model, and maintains a persistent **Memory Vault** across conversations and models.

---

## Key Capabilities

1. **Direct Hugging Face Hub Integration**
   - Search any repository on Hugging Face, filter by Coding / General / Reasoning / All Hugging Face, or paste any `owner/repo` or `https://huggingface.co/...` URL directly.
   - Displays exact quantization badges (`Q4_K_M`, `Q5_K_M`, `Q8_0`, `IQ4_XS`, etc.) and **iPhone 14 Pro Max 6 GB RAM Compatibility Scores**.
   - Resumable downloads (`Pause` / `Resume` / `Cancel` with live speed and ETA), optional Keychain-stored Hugging Face Access Token (`hf_...`) for gated/private models, plus local `.gguf` import from the iOS **Files** app.

2. **Automatic Anti-Repetition & Anti-Hallucination Engine**
   - Introspects every loaded model's GGUF header (`general.architecture`, `n_ctx_train`, parameter count, embedded chat templates, and sampling hints).
   - Applies the model's exact chat template via `llama_chat_apply_template` with architecture-specific EOG & stop sequences (`<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, etc.).
   - Eliminates continuous repetition with a 3-layer stack:
     - **`llama.cpp` DRY ("Don't Repeat Yourself")** n-gram sequence breaker (`llama_sampler_init_dry`)
     - Architecture-calibrated **repeat, frequency, and presence penalties** (`llama_sampler_init_penalties`)
     - Real-time streaming **`RepetitionGuard`** watchdog that detects and trims degenerate phrase/paragraph loops.
   - Reduces hallucination via **`min_p` low-confidence tail truncation** (`0.08–0.10`), low grounded temperature (`0.14–0.22`), and strict truthfulness system directives.

3. **Production-Ready Complete Coding Mode**
   - `TaskClassifier` automatically detects coding prompts and follow-up engineering turns.
   - Applies deterministic coding parameters (`temp = 0.14`, `min_p = 0.08`, code-safe `DRY = 0.55` with `allowed_length = 4` so valid repeated syntax is never penalized).
   - Enforces complete, runnable, zero-placeholder production code (no `// TODO` or `// ... rest of code`), renders scrollable monospaced code cards with **1-tap Copy Code**, and automatically continues generation (`CodeCompletenessGuard`) if a multi-hundred-line response ends with an unclosed code fence.

4. **Maximum Token Allocation (`MaxTokenAllocator`)**
   - Reads the AI model's true `n_ctx_train` from GGUF metadata and pairs **Flash Attention** with **Quantized KV Cache (`Q8_0` / `Q4_0`)** against real-time `os_proc_available_memory()` on iPhone 14 Pro Max.
   - Allocates the full remaining context window (`allocatedContext - promptTokens`) for output generation rather than capping responses to small fixed limits.

5. **Persistent On-Device Memory Vault**
   - Automatically extracts and saves durable facts, coding stack preferences, and explicit `"Remember that..."` instructions into `MemoryVault.json`.
   - Relevant and pinned memories are retrieved and injected into every future prompt—even after switching to a different Hugging Face model—with each message showing which saved memories were referenced.

---

## Sideloading on iPhone 14 Pro Max (ESign or Feather)

Every push to `main` triggers [`.github/workflows/build-ipa.yml`](.github/workflows/build-ipa.yml) on GitHub Actions (`xcode-27` with iOS 27 SDK) and produces two unsigned `.ipa` packages in both **GitHub Releases** and **Actions Artifacts**:

| IPA File | When to Use |
| --- | --- |
| **`LocalModel-Unsigned.ipa`** | **Recommended default.** Clean minimal entitlements — works with **any** signing certificate & `.mobileprovision` in **ESign** or **Feather**. |
| **`LocalModel-ExtendedRAM-Unsigned.ipa`** | Includes `com.apple.developer.kernel.increased-memory-limit` — use if your signing certificate's provisioning profile includes Extended Memory (~4.7 GB usable RAM on iPhone 14 Pro Max). |

### Installing with Feather
1. Open the **Releases** page of this repository on your iPhone 14 Pro Max and download `LocalModel-Unsigned.ipa` (or copy its direct release asset URL).
2. Open **Feather** → **Library** → tap **`+`** → **Import from Files** (or **Import from URL**).
3. Tap **LocalModel AI** → **Sign** using your imported certificate + provisioning profile → **Install**.

### Installing with ESign
1. Download `LocalModel-Unsigned.ipa` from **GitHub Releases** (or unzip the `LocalModel-iOS-Unsigned-IPA` artifact from the **Actions** tab).
2. Open **ESign** → **Files** → tap **Import** and select `LocalModel-Unsigned.ipa`.
3. Tap the imported file → **Import to App Library** → go to **Apps** → tap **LocalModel AI** → **Signature** → **Signature** → **Install**.

---

## Recommended Hugging Face Models for iPhone 14 Pro Max (6 GB RAM)

- **Best Coding (Fast & Accurate):** `Qwen/Qwen2.5-Coder-3B-Instruct-GGUF` (`Q4_K_M` or `Q5_K_M`)
- **Best General Accuracy & Clarity:** `Qwen/Qwen2.5-3B-Instruct-GGUF` (`Q4_K_M`) or `bartowski/Llama-3.2-3B-Instruct-GGUF` (`Q4_K_M`)
- **Best Reasoning:** `bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF` (`Q5_K_M` or `Q8_0`)
- **Ultra-Fast Lightweight:** `bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF` (`Q5_K_M`)