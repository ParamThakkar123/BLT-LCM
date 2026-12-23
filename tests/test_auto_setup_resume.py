"""Tests for the experiment driver's resume decisions.

``scripts/auto_setup.sh`` skips a step when its results already exist -- on this
disk, or pushed to the results refs by another machine. These tests drive the
real script against a throwaway checkout whose "GitHub" is a local bare repo, so
nothing here touches the working copy, the network, or a GPU.

Steps are launched through ``UV_RUN_OVERRIDE=echo``: the driver's decisions are
what is under test, not the training scripts, so a step that runs simply echoes
its command line and exits 0.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

BASH = shutil.which("bash") or ""
pytestmark = pytest.mark.skipif(not BASH, reason="the driver is a bash script")

DRIVER = os.path.join(os.path.dirname(__file__), "..", "scripts", "auto_setup.sh")

# The grid cell every test uses: fraction 0.25, seed 42, published as this run.
MT_STEP = "mt:f0.25_s42"
MT_RUN = "lcm_blt_mt_fraction0.25_s42"
MT_CSV = "blt_lcm_mt_0.25_s42.csv"

# The driver names the published state directory after the machine; these tests
# pin it so the assertions have a path to look at. `slug()` in the driver.
HOST = "testnode"
MT_SLUG = "mt_f0.25_s42"


def git(*args, cwd):
    return subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True
    )


def mt_record(*, epochs=3, epochs_run=3, seed=42, data_seed=42, fraction=0.25,
              finished="2026-08-16T12:00:00Z"):
    """A published record shaped like the one train_lcm_blt_mt.py writes."""
    return {
        "run_name": MT_RUN,
        "script": "train_lcm_blt_mt.py",
        "finished_utc": finished,
        "hyperparameters": {
            "epochs": epochs,
            "fraction": fraction,
            "seed": seed,
            "data_seed": data_seed,
            "noise_levels": [0.0, 0.1, 0.2],
            "entropy_model": "patching_scratch/entropy_model_bilingual.pt",
            "encoder": "blt",
            "test_examples": 3000,
        },
        "metrics": {"epochs_run": epochs_run},
        "info": {"mode": "fixed", "stop_reason": "reached the --epochs cap of %d" % epochs},
        "environment": {"git_commit": "deadbee", "git_branch": "main"},
    }


# Two systems per noise level: the LCM and the no-LCM direct ablation.
NOISE_CSV = "model,fraction,noise,seed,BLEU\n" + "".join(
    f"{m},0.25,{n},42,10.0\n" for n in (0.0, 0.1, 0.2) for m in ("blt_lcm_mt", "blt_direct")
)


@pytest.fixture
def checkout(tmp_path):
    """A BLT-LCM-shaped checkout with a bare 'origin' it can fetch from."""
    repo = tmp_path / "repo"
    (repo / "lcm_scripts").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='blt-lcm'\n", encoding="utf-8")
    (repo / "scripts").mkdir()
    shutil.copy(DRIVER, repo / "scripts" / "auto_setup.sh")
    # The driver publishes its state directory through these two, so the
    # checkout under test has to carry them like the real one does.
    for name in ("publish_state.py", "results_sync.py"):
        shutil.copy(
            os.path.join(os.path.dirname(__file__), "..", "lcm_scripts", name),
            repo / "lcm_scripts" / name,
        )

    git("init", "-b", "main", cwd=repo)
    git("config", "user.email", "test@example.com", cwd=repo)
    git("config", "user.name", "Test", cwd=repo)
    git("add", "-A", cwd=repo)
    git("commit", "-m", "seed", cwd=repo)

    remote = tmp_path / "remote.git"
    git("init", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    git("remote", "add", "origin", str(remote), cwd=repo)
    git("push", "-u", "origin", "main", cwd=repo)

    # Stage 2 refuses to start without the decoder and pooler on disk; the tests
    # that care about the checkpoints being absent remove them explicitly.
    (repo / "lcm_models").mkdir()
    for name in DECODER_FILES:
        (repo / "lcm_models" / name).write_bytes(b"fake")
    return repo


def publish(repo, run_name, record, files=None, *, branch="main"):
    """Push a run record to the remote WITHOUT putting it in the checkout.

    A separate clone stands in for the machine that produced the results, which
    is the situation being tested: the record exists on GitHub and nowhere on
    the driver's disk.
    """
    publisher = repo.parent / f"publisher-{branch}"
    if not publisher.exists():
        git("clone", "--branch", "main", str(repo.parent / "remote.git"),
            str(publisher), cwd=repo.parent)
        git("config", "user.email", "pub@example.com", cwd=publisher)
        git("config", "user.name", "Publisher", cwd=publisher)
        if branch != "main":
            git("checkout", "-b", branch, cwd=publisher)

    out = publisher / "results" / "runs" / run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    for name, text in (files or {}).items():
        (out / name).write_text(text, encoding="utf-8")
    git("add", "-A", cwd=publisher)
    git("commit", "-m", f"results: {run_name}", cwd=publisher)
    git("push", "origin", branch, cwd=publisher)


def drive(repo, *args, **env):
    """Run the driver over this checkout and return its combined output."""
    state = repo.parent / "state"
    (state / "state").mkdir(parents=True, exist_ok=True)
    # The dependency install is not what these tests are about.
    (state / "state" / "setup_deps.done").write_text("pretend", encoding="utf-8")

    environment = dict(os.environ)
    environment.update(
        {
            "REPO_DIR": str(repo),
            "STATE_DIR": str(state),
            "UV_RUN_OVERRIDE": "echo",
            "VRAM_MB": "8000",
            # Local bare remote, so the fetch is real but offline.
            "RESULTS_FETCH": "1",
            # A fixed name for the published state directory: the default is
            # the hostname, which no assertion can predict.
            "STATE_PUBLISH_ID": HOST,
            # Committing the mirror is part of what these tests check; pushing
            # it is opted into per test.
            "BLT_LCM_PUSH_RESULTS": "0",
        }
    )
    environment.update({k: str(v) for k, v in env.items()})
    proc = subprocess.run(
        [BASH, "scripts/auto_setup.sh", *args],
        cwd=str(repo), capture_output=True, text=True, env=environment,
    )
    return proc.stdout + proc.stderr


def ran(output, step=MT_STEP):
    """Did the driver actually launch the step's command?"""
    return "train_lcm_blt_mt.py" in output if step == MT_STEP else "blt_decoder.py" in output


# --------------------------------------------------------------------------- #
# Published results decide what is still pending
# --------------------------------------------------------------------------- #


def test_a_published_cell_is_not_run_again(checkout):
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP)

    assert "published on origin/main" in out
    assert not ran(out)
    marker = checkout.parent / "state" / "state" / "mt_f0.25_s42.done"
    assert "published on origin/main" in marker.read_text(encoding="utf-8")


def test_a_published_cell_short_of_its_epochs_is_run(checkout):
    publish(checkout, MT_RUN, mt_record(epochs_run=1), {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP)

    assert "1/3 epochs trained" in out
    assert ran(out)


def test_a_published_cell_missing_noise_levels_is_run(checkout):
    """The CSV is written after the last noise level, so a short one is partial."""
    partial = "model,fraction,noise,seed,BLEU\nblt_lcm_mt,0.25,0.0,42,10.0\n"
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: partial})
    out = drive(checkout, "--only", MT_STEP)

    assert "1/6 result rows" in out
    assert ran(out)


def test_a_published_cell_for_another_configuration_is_ignored(checkout):
    publish(checkout, MT_RUN, mt_record(data_seed=7), {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP)

    assert "different configuration" in out and "data_seed" in out
    assert ran(out)


def test_a_published_record_without_its_metrics_csv_is_ignored(checkout):
    publish(checkout, MT_RUN, mt_record())
    out = drive(checkout, "--only", MT_STEP)

    assert f"carries no {MT_CSV}" in out
    assert ran(out)


def test_the_newest_record_across_refs_wins(checkout):
    """A later run that did not finish must not be masked by an older one."""
    publish(checkout, MT_RUN, mt_record(finished="2026-01-01T00:00:00Z"),
            {MT_CSV: NOISE_CSV})
    publish(checkout, MT_RUN,
            mt_record(epochs_run=1, finished="2026-09-09T00:00:00Z"),
            {MT_CSV: NOISE_CSV}, branch="experiment")
    out = drive(checkout, "--only", MT_STEP,
                RESULTS_REFS="origin/main origin/experiment")

    assert "1/3 epochs trained" in out
    assert ran(out)


def test_published_results_can_be_ignored(checkout):
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP, REMOTE_RESULTS=0)

    assert "published on origin/main" not in out
    assert ran(out)


def test_an_unreachable_remote_is_not_fatal(checkout):
    """A driver that cannot fetch still runs; it just knows less."""
    git("remote", "set-url", "origin", str(checkout.parent / "gone.git"), cwd=checkout)
    out = drive(checkout, "--only", MT_STEP)

    assert ran(out)
    assert "could not fetch" in out


# --------------------------------------------------------------------------- #
# Published record != the files this machine needs
# --------------------------------------------------------------------------- #


# The driver trains the bilingual concept space under new names, so neither the
# collapsed v1 checkpoints (blt_decoder.pth / blt_pooler.pth) nor the
# Marathi-only v2 ones can ever be picked up.
DECODER_RUN = "blt_decoder_bi"
DECODER_FILES = ("blt_decoder_bi.pth", "blt_pooler_bi.pth")


def decoder_record(run_name=DECODER_RUN, num_sentences=300000):
    return {
        "run_name": run_name,
        "script": "blt_decoder.py",
        "finished_utc": "2026-08-16T10:00:00Z",
        "hyperparameters": {
            "epochs": 10,
            "num_sentences": num_sentences,
            "entropy_model": "patching_scratch/entropy_model_bilingual.pt",
            "mode": "bilingual",
            "encoder": "blt",
        },
        "metrics": {"epochs_run": 10},
        "info": {"mode": "fixed"},
        "environment": {"git_commit": "deadbee"},
    }


def test_a_producer_step_still_runs_when_its_checkpoints_are_absent(checkout):
    """The decoder's outputs are never published, and Stage 2 loads them."""
    for name in DECODER_FILES:
        (checkout / "lcm_models" / name).unlink()
    publish(checkout, DECODER_RUN, decoder_record())
    out = drive(checkout, "--only", "decoder")

    assert "never published and are missing here" in out
    assert "blt_decoder.py" in out


def test_a_producer_step_is_skipped_when_its_checkpoints_are_here(checkout):
    publish(checkout, DECODER_RUN, decoder_record())
    out = drive(checkout, "--only", "decoder")

    assert "published on origin/main" in out
    assert "blt_decoder.py" not in out


def test_trusting_producers_skips_it_anyway(checkout):
    for name in DECODER_FILES:
        (checkout / "lcm_models" / name).unlink()
    publish(checkout, DECODER_RUN, decoder_record())
    out = drive(checkout, "--only", "decoder", TRUST_REMOTE_PRODUCERS=1)

    assert "published on origin/main" in out
    assert "blt_decoder.py" not in out


def test_a_published_v1_decoder_is_not_finished_work(checkout):
    """v1 ignored its concept; its record must not stand in for the v2 run."""
    for name in ("blt_decoder.pth", "blt_pooler.pth"):
        (checkout / "lcm_models" / name).write_bytes(b"stale v1")
    publish(checkout, "blt_decoder", decoder_record("blt_decoder", 50000))
    out = drive(checkout, "--only", "decoder")

    assert "blt_decoder.py" in out
    assert "blt_decoder_bi.pth" in out


def test_a_published_cell_decoded_with_v1_is_run_again(checkout):
    record = mt_record()
    record["hyperparameters"]["decoder"] = "lcm_models/blt_decoder.pth"
    record["hyperparameters"]["pooler"] = "lcm_models/blt_pooler.pth"
    publish(checkout, MT_RUN, record, {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP)

    assert "different configuration" in out
    assert ran(out)


def test_strict_mode_rejects_a_record_from_unknown_code(checkout):
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP, REMOTE_STRICT=1)

    # The record names a commit this checkout does not contain.
    assert "not an ancestor of HEAD" in out
    assert ran(out)


def test_strict_mode_accepts_a_record_from_code_we_have(checkout):
    head = git("rev-parse", "HEAD", cwd=checkout).stdout.strip()
    record = mt_record()
    record["environment"]["git_commit"] = head
    publish(checkout, MT_RUN, record, {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP, REMOTE_STRICT=1)

    assert "published on origin/main" in out
    assert not ran(out)


# --------------------------------------------------------------------------- #
# The marker still wins, and --force overrides everything
# --------------------------------------------------------------------------- #


def test_force_reruns_a_published_cell(checkout):
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP, "--force")

    assert ran(out)


def test_a_published_cell_is_only_looked_up_once(checkout):
    """The second run skips on the driver's own marker, without any git call."""
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    drive(checkout, "--only", MT_STEP)
    out = drive(checkout, "--only", MT_STEP)

    assert "already done" in out
    assert not ran(out)


# --------------------------------------------------------------------------- #
# The driver's own state directory is published, and finished steps are
# restored into it from what they published
# --------------------------------------------------------------------------- #


def published_state(repo, *parts):
    return repo.joinpath("results", "auto_setup", HOST, *parts)


def test_the_state_directory_is_published_and_committed(checkout):
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP)

    assert "publishing the driver state directory" in out
    # The marker and the manifest -- the record of what this machine did.
    assert published_state(checkout, "state", f"{MT_SLUG}.done").exists()
    assert "already_complete" in published_state(
        checkout, "manifest.jsonl"
    ).read_text(encoding="utf-8")
    assert published_state(checkout, "README.md").exists()

    committed = git("show", "--name-only", "--format=", "HEAD", cwd=checkout).stdout
    assert f"results/auto_setup/{HOST}/state/{MT_SLUG}.done" in committed
    assert "state: auto_setup" in git("log", "-1", "--format=%s", cwd=checkout).stdout


def test_a_published_cell_s_files_are_restored_and_republished(checkout):
    """The step ran somewhere else; its results end up here all the same."""
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--only", MT_STEP)

    assert "restored" in out and "published file(s) from origin/main" in out
    # Into the checkout, which did not have this run's results at all ...
    restored = checkout / "results" / "runs" / MT_RUN / MT_CSV
    assert restored.exists()
    assert restored.read_text(encoding="utf-8") == NOISE_CSV
    # ... into the step's artifacts ...
    state = checkout.parent / "state" / "artifacts" / MT_SLUG
    assert (state / MT_CSV).exists()
    assert (state / "run.json").exists()
    # ... and out again with the published state directory.
    assert published_state(checkout, "artifacts", MT_SLUG, MT_CSV).exists()


def test_restoring_does_not_overwrite_this_machine_s_own_results(checkout):
    mine = checkout / "results" / "runs" / MT_RUN
    mine.mkdir(parents=True)
    (mine / MT_CSV).write_text("mine,not,theirs\n", encoding="utf-8")
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    drive(checkout, "--only", MT_STEP)

    assert (mine / MT_CSV).read_text(encoding="utf-8") == "mine,not,theirs\n"


def test_restoring_can_be_switched_off(checkout):
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    drive(checkout, "--only", MT_STEP, RESTORE_PUBLISHED=0)

    assert not (checkout / "results" / "runs" / MT_RUN / MT_CSV).exists()


def test_a_step_finished_on_an_earlier_run_is_restored_too(checkout):
    """The marker short-circuits the step, but its files still get pulled back."""
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    drive(checkout, "--only", MT_STEP)
    # Wipe what the first run restored, and the note saying it did.
    shutil.rmtree(checkout / "results" / "runs" / MT_RUN)
    shutil.rmtree(checkout.parent / "state" / "artifacts" / MT_SLUG)

    out = drive(checkout, "--only", MT_STEP)

    assert "already done" in out
    assert (checkout / "results" / "runs" / MT_RUN / MT_CSV).exists()


def test_publish_state_runs_nothing(checkout):
    publish(checkout, MT_RUN, mt_record(), {MT_CSV: NOISE_CSV})
    out = drive(checkout, "--publish-state")

    assert not ran(out)
    assert "blt_decoder.py" not in out
    assert (checkout / "results" / "runs" / MT_RUN / MT_CSV).exists()
    assert published_state(checkout, "artifacts", MT_SLUG, MT_CSV).exists()
    assert "--publish-state finished" in out


def test_the_published_state_can_be_pushed(checkout):
    out = drive(checkout, "--only", "nothing-matches-this", BLT_LCM_PUSH_RESULTS=1)

    assert "pushed auto_setup state" in out
    remote = checkout.parent / "remote.git"
    listing = git("ls-tree", "-r", "--name-only", "main", cwd=remote).stdout
    assert f"results/auto_setup/{HOST}/README.md" in listing


def test_publishing_the_state_can_be_switched_off(checkout):
    out = drive(checkout, "--only", "nothing-matches-this", PUBLISH_STATE=0)

    assert "publishing the driver state directory" not in out
    assert not (checkout / "results" / "auto_setup").exists()


def test_a_dry_run_publishes_nothing(checkout):
    out = drive(checkout, "--dry-run")

    assert not (checkout / "results" / "auto_setup").exists()
    assert "publishing the driver state directory" not in out


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__, "-q"]))


# --------------------------------------------------------------------------- #
# The plan itself: the bilingual pipeline, every encoder on one test set
# --------------------------------------------------------------------------- #


def test_the_plan_trains_a_shared_concept_space_and_three_mt_grids(checkout):
    # The driver skips analyses whose script is absent; stand them in.
    for name in ("fertility_audit.py", "fertility_chrf_scatter.py"):
        (checkout / "lcm_scripts" / name).write_text("", encoding="utf-8")
    (checkout / "morpheme_alignment").mkdir()
    (checkout / "morpheme_alignment" / "patch_alignment_eval.py").write_text("", encoding="utf-8")
    out = drive(checkout, "--list", REMOTE_RESULTS=0)

    assert "--text_cols english marathi" in out
    assert "--mode bilingual --encoder blt" in out
    assert "--mode bilingual --encoder bpe" in out
    for enc in ("blt", "bpe", "sonar"):
        assert f"--encoder {enc} " in out
    # Every MT cell is scored on the same fixed test split.
    mt_lines = [ln for ln in out.splitlines() if "train_lcm_blt_mt.py" in ln]
    assert mt_lines and all("--test_examples 3000" in ln for ln in mt_lines)
    # The next-sentence "baselines" are not in the MT benchmark any more.
    assert "--models bpe_transformer " in out
    assert "sonar_lcm" not in out.split("bench:baselines", 1)[1].split("\n", 2)[1]
    # The lambda-vs-gain analysis compares BLT with its BPE twin on the test set.
    assert "--corpus_file lcm_models/mt_test_refs.txt" in out
    assert "lcm_bpe_mt_fraction0.8_s42_hyps_noise0.txt" in out
    assert "analysis:patch_alignment" in out and "analysis:chunk_ablation" not in out
