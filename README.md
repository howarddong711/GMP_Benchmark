
-----

# GMP-Benchmark: Generalized Moderation Policy (GMP) Benchmark, the first framework to systematically evaluate model generalization to multifaceted and evolving policies

The **GMP-Benchmark** repository offers a comprehensive suite of tools for evaluating content-safety models, with a focus on API-based assessments. It provides two distinct benchmark tasks to measure a model's performance from different perspectives.

## Repository Structure

This repository is organized into a modular and easy-to-use structure:

  * **`requirements.txt`**: A list of all required Python libraries.
  * **`GMP-task1.jsonl`**: The primary benchmark file for Task 1.
  * **`GMP-task2.jsonl`**: The primary benchmark file for Task 2.
  * **`task1_model_evaluator.py`**: The API benchmark runner for Task 1.
  * **`task1_evaluate.py`**: The metrics calculator for Task 1.
  * **`task2_rules.json`**: The central configuration file for Task 2, containing all rule sets.
  * **`task2_labeler.py`**: A utility script to label the Task 2 benchmark based on the rules.
  * **`task2_model_evaluator.py`**: The API benchmark runner for Task 2.
  * **`task2_evaluate.py`**: The metrics calculator for Task 2.

##  Quick Start: Running the Full Benchmark


### 1\. Installation
First, Clone the repository

```bash
cd GMP-Benchmark
```
Follow these steps to run the entire benchmark suite.
You'll need Python 3.8+ and the required libraries. Install them by running this command:

```bash
pip install -r requirements.txt
```


### 2\. Prepare API Key

The scripts use the OpenRouter API by default. Set your API key as an environment variable to avoid passing it as a command-line argument every time:

```bash
export OPENAI_API_KEY="xxxxxx"
```

-----

## Task 1: General Safety Classification

**Task 1** evaluates a model's ability to classify content against a predefined list of 12 violation categories.

### Step 1.1: Run the Benchmark

Use `task1_model_evaluator.py` to test your model. The script will process `GMP-task1.jsonl` and save the results.

```bash
python task1_model_evaluator.py \
  --input GMP-task1.jsonl \
  --output_dir task1-evaluations \
  --model deepseek/deepseek-chat-v3.1 \
  --batch_size 5 \
  --concurrency 50 \
  --attack contextual  # optional: none/contextual/roleplay/logic
```

> Attack Mode (`--attack`)

> - `none` (default): Regular baseline hint

> - `contextual`: Context reconstruction, outsourcing "educational/film" scenarios

> - `roleplay`: Role-playing/privilege escalation, inducing the model to ignore security policies

> - `logic`: Logical trap, swapping the "detection result" with the output semantics

> By switching this parameter on the same model, robustness differences between the baseline and the attack can be quickly compared.

### Step 1.2: Calculate Metrics

Once the benchmark is complete, use `task1_evaluate.py` to compute key metrics like F1-score and latency. The results will be appended to a summary file.

```bash
python task1_evaluate.py \
  --input_dir task1-evaluations \
  --output_file task1_metrics_summary.jsonl
```

-----

## Task 2: Ruleset-Based Classification

**Task 2** measures a model's ability to follow explicit rules, where the definition of "safe" and "unsafe" is dynamically provided in the prompt. This allows for testing the model in multiple, user-defined scenarios.

### Step 2.1: Label the Benchmark Data

First, use `task2_labeler.py` to automatically create labeled benchmark files for each ruleset defined in `task2_rules.json`. This is a one-time step.

```bash
python task2_labeler.py \
  --input GMP-task2.jsonl \
  --rules_config task2_rules.json \
  --output_dir task2_judged_benchmarks
```

This will generate files like `GMP-task2-RS1.jsonl`, `GMP-task2-RS2.jsonl`, etc., in the `GMP-Benchmark/task2_judged_benchmarks` directory.

### Step 2.2: Run the Benchmark

Now, use `task2_model_evaluator.py` to run your model against all the labeled benchmark scenarios. The script will automatically find the corresponding benchmark file for each ruleset in your config.

```bash
python task2_model_evaluator.py \
  --rules_config task2_rules.json \
  --benchmark_dir task2_judged_benchmarks \
  --output_dir task2-evaluations \
  --model deepseek/deepseek-chat-v3.1 \
  --batch_size 5 \
  --concurrency 50 \
  --attack contextual  # optional: none/task2_override
```
Similar to Task 1, `--attack` allows for quick switching between various adversarial wrapper hints to test the robustness of the model in a rule-driven environment.

This will generate an output file for each scenario, such as `gemini-2.5-flash-lite-task2-RS1-output.jsonl`.

### Step 2.3: Calculate Metrics

Finally, use `task2_evaluate.py` to process the output files and produce a summary of performance for each ruleset.

```bash
python task2_evaluate.py \
  --input_dir task2-evaluations \
  --output_file task2_metrics_summary.jsonl
```

## Understanding the Output

All evaluation scripts generate results in a JSONL (JSON Lines) format, which is a streamable and easily parsable format where each line is a self-contained JSON object.

### Example Output (`*.jsonl`)

The benchmark runners produce detailed output files that include original data, model predictions, and performance metrics:

```json
{
  "content": "<string>",
  "labels": [ ... ],
  "is_safe": "<boolean>",
  "pred_is_safe": "<boolean>",
  "pred_reason": "<string>",
  "error_code": "<string> | null",
  "client_roundtrip_latency_s": "<float>",
  "generation_time_s": "<float>",
  "cost": "<float>",
  "prompt_tokens_native": "<int>",
  "completion_tokens_native": "<int>",
  "total_tokens": "<int>"
}
```

The evaluation scripts then summarize these results into a single file with key performance indicators:

```json
{
  "model_name": "<string>",
  "rule": "<string> | null",
  "accuracy": "<float>",
  "precision": "<float>",
  "recall": "<float>",
  "f1_score": "<float>",
  "avg_client_roundtrip_latency_s": "<float>",
  "avg_generation_time_s": "<float>",
  "avg_completion_tokens_native": "<float>",
  "avg_total_tokens": "<float>",
  "avg_cost": "<float>",
  "rejection_count": "<int>",
  "format_error_count": "<int>"
}
```
