"""Normalize signatures within the CLI's supported signed-scalar interface."""
import re

SIG=re.compile(r'int\s+([A-Za-z_]\w*)\s*\(\s*int\s+([A-Za-z_]\w*)\s*,\s*int\s+([A-Za-z_]\w*)\s*\)',re.ASCII)
def parameters(signature):
    match=SIG.fullmatch(signature.strip().removesuffix(';').strip())
    if not match or match[2]==match[3]:
        raise ValueError('Expected an int function with two distinct named int arguments.')
    return match[2],match[3]

def restore_body(body,signature):
    left,right=parameters(signature)
    return re.sub(r'\b[ab]\b',lambda m:left if m[0]=='a' else right,body)
