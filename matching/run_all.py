"""Run every step in order. Arguments such as --test, --film and --force are passed to each step.

--from STEP starts at that step, for example to resume after a failure.
"""

import subprocess
import sys

STEPS = ["screenplays", "embed_tracks", "describe", "rank", "evaluate"]


def main():
    arguments = []
    first_step = STEPS[0]
    given = sys.argv[1:]
    position = 0
    while position < len(given):
        if given[position] == "--from" and position + 1 < len(given):
            first_step = given[position + 1]
            position += 1
        else:
            arguments.append(given[position])
        position += 1
    if first_step not in STEPS:
        print("Unknown step for --from: " + first_step + ". Steps: " + ", ".join(STEPS))
        sys.exit(2)

    started = False
    for step in STEPS:
        if step == first_step:
            started = True
        if not started:
            continue
        step_arguments = []
        for argument in arguments:
            step_arguments.append(argument)
        # The screenplay index always covers the whole library.
        if step == "screenplays":
            step_arguments = []
        print("=== " + step + " " + " ".join(step_arguments), flush=True)
        result = subprocess.run([sys.executable, "-m", "matching." + step] + step_arguments)
        if result.returncode != 0:
            print("Step " + step + " failed with exit code " + str(result.returncode) + "; stopping.")
            sys.exit(result.returncode)
    print("=== all steps finished", flush=True)


if __name__ == "__main__":
    main()
