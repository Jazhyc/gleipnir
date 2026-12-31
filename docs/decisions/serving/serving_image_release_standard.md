# What every serving image and release must have

Status: current.
Date: 2026-12-31.

User decision, 2026-12-31. Image 2.0 first came out without the SSH and command options that 1.2
and 1.3 had, because nothing recorded them. Check this list before publishing an image or a model.

**The image**

- **Serves by default.** Without arguments it downloads and verifies the checkpoint for the GPU it
  finds, if the model folder is empty, and starts the server on port 8000. Arguments that start
  with `-` go to the server.
- **Runs any other command as given**, for example `bash`.
- **SSH.** With `PUBLIC_KEY` set (Runpod's convention) SSH starts beside the server, for that key
  only; `/start.sh` starts SSH alone. Host keys are made at start and never shipped.
- **Uses the hardware by default.** Memory for caches is sized automatically and the best measured
  settings are the defaults; options are for turning things off or setting them by hand.
- **Explains itself.** `--help` describes every option and the Docker options in the example command.
- **Starts fast.** Compiled kernels for every supported GPU are in the image.

**Publishing**

- Test a release candidate (`X.Y-rcN`) from the registry on a real Pod, through the default start
  and SSH, before moving the release tag. Scores on the 96 agent trajectories must match the
  stack that passed quality checks.
- Afterwards delete candidates and test tags, so the registry lists releases. GHCR lists the
  newest push first, so a leftover tag looks like the main image.

**Published numbers**

- Give Gleipnir's speed and cost on one Runpod B200, at one hourly price for every model in a table, and
  name the date of that price. Name another GPU only where nothing was measured on a B200.
  [Pricing](price_release_models_on_the_released_stack.md) otherwise stays as decided.
- The headline score is the full OOD suite; other cuts go beside it and say when they were chosen.
- State what was not measured, such as detection quality at long contexts.
- Name the model we recommend. It is Gleipnir 2 35B; Gleipnir 4B and 27B are for reproducing the
  report and for baselines.
