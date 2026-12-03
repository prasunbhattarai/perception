# Resuming the SDK runs (3 Dec 2026)

Everything is checkpointed per garment in `harness_results/<config>/ep/`; finished configurations are skipped.
To resume after a stop / reboot, from `D:\Perception` in Git Bash, start both lanes (2 heavy jobs = the RAM limit):

    sh studies/sdk_lane_a_resume.sh &     # ensemble test VR-mid -> model-error correlation (~15 min, not checkpointed)
    sh studies/sdk_lane_b_resume.sh &     # ensemble test VR start -> live SDK demo (~5 min, not checkpointed)

Then print the results:

    .venv/Scripts/python.exe -I studies/sdk_ensemble.py table
    .venv/Scripts/python.exe -I studies/sdk_gpuupdate.py table
    CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/Scripts/python.exe -I tests/test_sdk.py      # re-check after whole_object
