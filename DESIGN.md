# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table | Saved | It is the learned policy estimate and replaying training is unnecessary. |
| State-action visit counts | Saved | They determine the next decayed step size for each pair. |
| Shop state and demand generator state | Saved | The next sampled demand and current episode position must continue exactly. |
| Agent exploration generator state | Saved | The next random action must match an uninterrupted run. |
| Current inventory state | Saved and cross-checked against the shop state | Learning resumes from the next observation. |
| Fee, seed, learning settings, discount factor and days trained | Saved | Resume compatibility and evaluation need these values. |
| Legal-action mask, shop transition model and greedy policy | Recomputed | They are deterministic functions of the fixed shop parameters and Q table. |

The program could replay from only a seed and day count, but that would spend all earlier shop steps again on every resume. It would also depend on the exact same code and random-number behavior remaining available forever. Saving the learner and environment state avoids replay and makes the checkpoint self-contained for continuation.

## 2. Tools and storage

- **Checkpoint format:** JSON with a format version. It is readable and easy to validate; a binary array archive would be smaller but less inspectable. Illegal Q entries are stored as `null` and restored as negative infinity so the output hash follows the lab contract.
- **Command line library:** Python's `argparse`. It is part of the standard library and gives consistent option parsing; a third-party CLI library would add a dependency for a small interface.
- **Test tool:** `unittest` plus the supplied self-checks. It needs no extra package and exercises both learner functions and full CLI sessions; pytest would be a capable alternative but is not needed here.
- **Dependency pinning:** `requirements.txt` pins NumPy to an exact version. NumPy is the only external runtime dependency; using the Python standard library for the rest keeps installation small. A lockfile tool such as uv was an alternative.
- **CI:** GitHub Actions runs the same unittest command on pushes and pull requests using the required Python version. Local tests provide fast feedback; CI checks a clean runner as well.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing or malformed checkpoint | Prints a short error to stderr, exits non-zero, and does not emit JSON or write the requested checkpoint | `test_bad_checkpoint_has_short_error` |
| Resume setting mismatch | Rejects the resume before writing the output | `test_resume_mismatch_does_not_write_output` |
| Invalid CLI range | Prints a short argument error without a traceback | `test_invalid_arguments_are_short_errors` |
| Interrupted checkpoint replacement | Writes to a temporary file and replaces the destination only after serialization succeeds | Covered by the checkpoint round-trip and CLI tests; interruption itself is not injected |

The program does not recover from a hardware or filesystem failure during a read. It reports the underlying short operating-system error; recovering would require a second valid copy or backup policy.

## 4. AI-use declaration

I used ChatGPT/Codex to inspect the assignment and the supplied harness, implement the three learner functions and the command-line/checkpoint package, write tests and CI configuration, and draft this README and design note. The supplied `lab08_core.py` remains unchanged. I ran the tests and commands recorded in the repository while developing; the implementation and documentation in this repository were produced with this assistance.
