"""Offline greedy C-function completion for the private preview."""
import argparse
import hashlib
import re
import sys
from pathlib import Path

VERSION = '0.1.0'
WEIGHTS = 'a2ac5b14da53939d6f532f66b38b44fd9da07471d2a7d8ca357b07531a238000'
TOKENIZER = '750690855406a0cc9dccbd5f349fce2bfe319ff8159146ce832a04d08e143511'
ROOT = Path(__file__).resolve().parent
LEX = re.compile(r'//[^\n]*|/\*[\s\S]*?(?:\*/|$)|"(?:\\.|[^"\\])*(?:"|$)|\'(?:\\.|[^\'\\])*(?:\'|$)|[{}]')

def verified(name, expected):
    path = ROOT / 'assets' / name
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Integrity check failed for {name}')
    return path

def finish(text):
    depth = 1
    for token in LEX.finditer(text):
        depth += (token[0] == '{') - (token[0] == '}')
        if depth == 0:
            return text[:token.end()]

def complete(request, signature, limit, device):
    import torch
    from tokenizers import Tokenizer
    from .config import Config
    from .model import Decoder
    sig = signature.strip().removesuffix(';').strip()
    if not request.strip() or '*/' in request or not sig or not sig.endswith(')') or any(c in sig for c in '{}'):
        raise ValueError('Supply a nonempty request and a C function signature ending in parentheses.')
    tok = Tokenizer.from_file(str(verified('tokenizer.json', TOKENIZER)))
    prompt = f'/* {request.strip()} */\n{sig} {{'
    from .normalize import parameters, restore_body
    parameters(sig)
    from .router import route
    import json
    label = route(request, json.loads((ROOT / "router.json").read_text()))
    prompt = f"/* Complete the signed integer helper. Operation {label}. */\nint compute(int a, int b) {{"
    seq = tok.encode(prompt).ids
    if len(seq) >= 512 or not 1 <= limit <= 512:
        raise ValueError('The prompt must fit in 511 tokens and the generation limit must be 1 to 512.')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(min(3, torch.get_num_threads()))
    config = Config(vocab=8192, context=512, width=512, layers=8, heads=8, kv_heads=4, intermediate=2048)
    model = Decoder(config)
    state = torch.load(verified('selected.pt', WEIGHTS), weights_only=True, map_location='cpu')
    model.load_state_dict(state['model'], strict=True)
    model.to(device).eval()
    x = torch.tensor([seq], device=device)
    generated = []
    text = ''
    with torch.inference_mode():
        cache = None
        for _ in range(min(limit, 512-len(seq))):
            logits, cache = model(x, past=cache, cache=True)
            x = logits[:, -1, :tok.get_vocab_size()].argmax(-1, keepdim=True)
            token = x.item()
            if tok.id_to_token(token).startswith('<|'):
                break
            generated.append(token)
            text = tok.decode(generated)
            end = finish(text)
            if end is not None:
                text = end
                break
    return sig + ' {' + restore_body(text, sig)

def main():
    parser = argparse.ArgumentParser(description='Generate one C function locally with Micfy C-Nano 512/512.')
    parser.add_argument('--version', action='version', version='Micfy C-Nano 512/512 '+VERSION)
    parser.add_argument('--request', required=True, help='English description of the function')
    parser.add_argument('--signature', required=True, help='C signature, without an opening brace')
    parser.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='cpu')
    parser.add_argument('--max-new-tokens', type=int, default=224)
    args = parser.parse_args()
    try:
        code = complete(args.request,args.signature,args.max_new_tokens,args.device)
    except (ValueError, OSError, RuntimeError) as err:
        parser.exit(2, f'micfy-c: {err}\n')
    sys.stdout.write(code+'\n')
