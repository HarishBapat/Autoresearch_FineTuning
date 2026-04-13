"""
run_experiment.py — DO NOT EDIT.
The agent runs this. It calls train.py, captures stdout,
parses the final val_loss, and writes result.txt.
"""

import subprocess
import sys
import re
from pathlib import Path
from datetime import datetime

LOG_FILE = Path("run.log")
RESULT_FILE = Path("result.txt")

def parse_val_loss(log_text: str) -> float | None:
    """
    Parses val_loss from LitGPT stdout.
    LitGPT prints lines like:
      val loss 2.3412, val ppl 10.39, ...
    or
      Epoch 1, iter 100: val loss 2.3412
    Adjust the pattern below if your output format differs.
    """
    # Matches patterns like "val loss 2.3412" or "val_loss: 2.3412"
    patterns = [
        r"val[_ ]loss[:\s]+([0-9]+\.[0-9]+)",
        r"'val/loss':\s*([0-9]+\.[0-9]+)",
        r"val loss\s*=\s*([0-9]+\.[0-9]+)",
    ]
    matches = []
    for pattern in patterns:
        matches += re.findall(pattern, log_text, re.IGNORECASE)
    if not matches:
        return None
    # Return the LAST val_loss found (final validation)
    return float(matches[-1])


def main():
    print(f"[run_experiment] Starting at {datetime.now().strftime('%H:%M:%S')}")
    print(f"[run_experiment] Logging to {LOG_FILE}")

    # Run train.py, tee output to file and terminal simultaneously
    with open(LOG_FILE, "w") as log:
        process = subprocess.Popen(
            [sys.executable, "train.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        output_lines = []
        for line in process.stdout:
            print(line, end="")       # show in terminal
            log.write(line)           # save to file
            output_lines.append(line)
        process.wait()

    full_output = "".join(output_lines)
    val_loss = parse_val_loss(full_output)

    if val_loss is not None:
        print(f"\n[run_experiment] Final val_loss: {val_loss:.4f}")
        RESULT_FILE.write_text(str(val_loss))
    else:
        print("\n[run_experiment] WARNING: Could not parse val_loss from output.")
        print("Check run.log and update the parse_val_loss() pattern if needed.")
        RESULT_FILE.write_text("PARSE_FAILED")

    return_code = process.returncode
    if return_code != 0:
        print(f"[run_experiment] Training exited with code {return_code}")
        sys.exit(return_code)


if __name__ == "__main__":
    main()
