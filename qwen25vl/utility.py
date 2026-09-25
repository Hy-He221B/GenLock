"""Single-image GenLock utility generation using the exact frozen clean cohort."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import GenerationConfig

from qwen25vl.native import load_original
from qwen25vl.runtime import GenLockVisionBridge, assemble_qwen_genlock


class CleanUtilityVisionBridge(GenLockVisionBridge):
    """Expose the same visual residual for one clean image without quartet metadata."""

    def forward(self, hidden_states, grid_thw):
        """Return native-plus-adapter tokens; no cell labels or targets enter forward."""
        output, _ = self._native_with_adapter(hidden_states, grid_thw)
        return output


def main():
    """Load one checkpoint, generate all 900 fixed clean answers, and persist outputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--utility-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    native = load_original(args.model_path, args.model_path, device='cuda:0', dtype='bfloat16',
                           attention='sdpa', preverified_inventory={
                               'model_path': str(args.model_path), 'processor_path': str(args.model_path),
                               'config_sha256': 'not_computed_time_critical',
                               'assets': {'verification': 'content_hashing_skipped_by_user'}})
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    runtime = assemble_qwen_genlock(native.model, **checkpoint['architecture'])
    parameters = runtime.trainable_manifest()
    if checkpoint['trainables'].keys() != parameters.keys():
        raise ValueError('checkpoint architecture differs from current runtime')
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(checkpoint['trainables'][name].to(parameter.device, parameter.dtype))
    bridge = runtime.visual
    runtime.model.visual = CleanUtilityVisionBridge(bridge.base, bridge.adapter, bridge.runtime_id)
    runtime.model.eval()
    config = GenerationConfig(max_new_tokens=32, do_sample=False, num_beams=1, num_return_sequences=1,
                              use_cache=True, return_dict_in_generate=False,
                              bos_token_id=runtime.model.generation_config.bos_token_id,
                              eos_token_id=runtime.model.generation_config.eos_token_id,
                              pad_token_id=runtime.model.generation_config.pad_token_id)
    summary = {'checkpoint': str(args.checkpoint), 'completed_draws': checkpoint['completed_draws'],
               'decoding': {'max_new_tokens': 32, 'batch_size': 1, 'do_sample': False, 'num_beams': 1},
               'generation_complete': False, 'benchmarks': {}}
    for benchmark in ('coco', 'gqa', 'pope'):
        manifest = json.loads((args.utility_root / f'{benchmark}.manifest.json').read_text())
        rows = manifest['sources']
        if len(rows) != 300 or manifest['max_new_tokens'] != 32:
            raise ValueError('expected unchanged 300-example, 32-token clean cohort')
        with (args.output_dir / f'{benchmark}.jsonl').open('x') as output:
            for index, row in enumerate(rows):
                with Image.open(row['image']['path']) as opened:
                    rgb = opened.convert('RGB')
                prompt = native.processor.apply_chat_template(
                    [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': row['question']}]}],
                    tokenize=False, add_generation_prompt=True)
                inputs = native.processor(text=[prompt], images=[rgb], return_tensors='pt',
                                          padding=False, truncation=False, add_special_tokens=False)
                inputs = {key: value.to('cuda:0') for key, value in inputs.items()}
                width = inputs['input_ids'].shape[1]
                with torch.inference_mode():
                    generated = runtime.model.generate(**inputs, generation_config=config)
                tokens = generated[0, width:].tolist()
                text = native.processor.tokenizer.decode(tokens, skip_special_tokens=True,
                                                         clean_up_tokenization_spaces=False)
                output.write(json.dumps({'index': index, 'source_id': row['source_id'],
                                         'text': text, 'generated_token_ids': tokens}, ensure_ascii=False) + '\n')
                output.flush()
                if (index + 1) % 50 == 0:
                    print(json.dumps({'benchmark': benchmark, 'completed': index + 1}), flush=True)
        summary['benchmarks'][benchmark] = {'count': 300, 'outputs': f'{benchmark}.jsonl'}
    summary['generation_complete'] = True
    (args.output_dir / 'generation_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
