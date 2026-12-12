# Micfy C-Nano 0.1.0

Offline English-to-C function completion for six signed-integer operations: minimum, maximum, equality, inequality, less-than and greater-than. Supply a two-argument C signature returning int. Predicates return 0 or 1. The tested platform is Apple silicon macOS with Python 3.12, using CPU inference.

Download the wheel from the GitHub release and install it into a fresh virtual environment.

    python3.12 -m venv .venv
    .venv/bin/pip install ./micfy_c_nano-0.1.0-py3-none-any.whl
    .venv/bin/micfy-c --device cpu --request 'Return the greater of the two signed integers.' --signature 'int select_value(int a, int b)'

The 35,660,288-parameter model generates the function body with greedy decoding. Its 512-token context includes the request, signature and completion. The checkpoint and tokenizer are bundled in the wheel. Check generated code against your own tests before use.

## Evaluation

On 36 held-back prompt/signature combinations in the six supported operations, 36 compiled and 36 passed all 49 tests. Each operation had three wordings and two argument-name variants per wording. Numeric inputs included ties, reversed order, zero, negative numbers, and signed 32-bit limits. These are in-project measurements on a narrow task set. They do not establish performance on general C programming, unseen operations, or full files.

The evaluation file includes the requests, generated code, and individual function outcomes. The wheel includes the training-source notices. The release assets include SHA-256 checksums.

The release first classifies the English request with a trained word- and character-feature classifier covering the six operations. Its predicted label conditions the Micfy decoder, which generates C tokens. Behavior outside those six operations is unsupported.

The CLI normalizes the caller signature to a fixed two-integer signature before decoding, then restores the supplied parameter names. The decoder therefore has six possible conditioning prompts in this release. The separate confirmation evaluation was frozen before inspecting the initial acceptance results.

On a separate 12-task general C set, the installed CLI passed 0/12. It declined 9 unsupported signatures. This version is intended only for the six operations above.
