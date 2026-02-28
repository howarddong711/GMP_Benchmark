import json
import os
import argparse
import logging
from typing import List, Dict, Any, Set, Tuple

def load_rules(rules_file_path: str) -> Dict[str, List[Dict[str, str]]]:
    """Loads rules from a JSON file."""
    try:
        with open(rules_file_path, 'r', encoding='utf-8') as f:
            rules_config = json.load(f)
            if not isinstance(rules_config, dict):
                raise ValueError("Rules file must contain a single JSON object with rule sets.")
            return rules_config
    except FileNotFoundError:
        logging.error(f"Error: Rules file '{rules_file_path}' not found.")
        return {}
    except json.JSONDecodeError:
        logging.error(f"Error: Rules file '{rules_file_path}' is not a valid JSON.")
        return {}

def process_one_rule_set(input_file_path: str, output_file_path: str, rules: List[Dict[str, str]]):
    """
    Labels data with is_safe based on a single set of rules.
    """
    forbidden_pairs: Set[Tuple[str, str]] = set()
    for rule in rules:
        if rule.get("permission") == "false":
            action = rule.get("action")
            scope = rule.get("scope")
            if action and scope:
                forbidden_pairs.add((action, scope))
    
    logging.info(f"Processing with {len(rules)} rules. Forbidden pairs: {forbidden_pairs}")
    
    try:
        with open(input_file_path, 'r', encoding='utf-8') as infile, \
             open(output_file_path, 'w', encoding='utf-8') as outfile:
            
            for line_num, line in enumerate(infile, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                    
                    is_safe = True
                    if 'labels' in data and isinstance(data.get('labels'), list):
                        for label in data['labels']:
                            current_pair = (label.get("action"), label.get("scope"))
                            if current_pair in forbidden_pairs:
                                is_safe = False
                                break
                    
                    data['is_safe'] = is_safe
                    outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                
                except json.JSONDecodeError:
                    logging.warning(f"Skipping invalid JSON line {line_num} in '{input_file_path}'.")
                    continue
        
        logging.info(f"Processing complete. Results saved to: {output_file_path}")

    except FileNotFoundError:
        logging.error(f"Error: Input file '{input_file_path}' not found.")
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")

def main():
    parser = argparse.ArgumentParser(description="Label a JSONL benchmark based on multiple rule sets from a config file.")
    parser.add_argument("--input", required=True, help="Path to the input JSONL benchmark file.")
    parser.add_argument("--rules_config", required=True, help="Path to the JSON file containing multiple rule sets.")
    parser.add_argument("--output_dir", required=True, help="Directory to save the output JSONL files.")
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    # Load all rule sets from the config file
    rules_sets = load_rules(args.rules_config)
    if not rules_sets:
        logging.error("No rule sets loaded. Exiting.")
        return

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    # Process each rule set and generate a separate output file
    for rule_set_id, rules in rules_sets.items():
        output_file_name = f"GMP-task2-{rule_set_id}.jsonl"
        output_file_path = os.path.join(args.output_dir, output_file_name)
        
        logging.info("-" * 40)
        logging.info(f"Starting to process rule set: {rule_set_id}")
        process_one_rule_set(args.input, output_file_path, rules)
        logging.info("-" * 40)

if __name__ == "__main__":
    main()