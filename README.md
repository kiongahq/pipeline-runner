# pipeline-runner

[![CI](https://github.com/kiongahq/pipeline-runner/actions/workflows/ci.yml/badge.svg)](https://github.com/kiongahq/pipeline-runner/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENCE)

Runs Kionga pipelines as graphs of containers on a single host, through Prefect.

## Background

Kionga is a self-hosted platform for machine learning, data and AI agents. A
pipeline in Kionga is a versioned graph of container steps (see
[contracts](https://github.com/kiongahq/contracts)). When you start a run, the
[platform](https://github.com/kiongahq/platform) gateway validates the definition
and submits it to Prefect; this runner picks the run up and executes it.

Each step starts as soon as its own dependencies succeed, with parallel branches,
conditions, retries with backoff, timeouts and CPU, memory and GPU limits. Step
status, exit codes, image digests and container output stream back to the gateway,
so you follow the run live in the console. The runner also serves the built-in
scikit-learn training pipeline.

The runner starts containers through the Docker socket, which is root-equivalent
on the host, so it is meant for a single trusted host. On Kubernetes the gateway
runs steps as Jobs instead.

## Install

The image is published as `ghcr.io/kiongahq/pipeline-runner`. To build it:

```bash
git clone git@github.com:kiongahq/pipeline-runner.git
cd pipeline-runner
docker build -t ghcr.io/kiongahq/pipeline-runner:dev .
```

## Usage

The [deploy](https://github.com/kiongahq/deploy) repository runs the runner with
Prefect, MLflow and the gateway. To run it on its own, point it at a Prefect server
and a gateway:

```bash
docker run --rm \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -e PREFECT_API_URL=http://prefect-server:4200/api \
  -e KIONGA_URL=http://gateway:8080 \
  -e KIONGA_TOKEN="$KIONGA_INTERNAL_TOKEN" \
  ghcr.io/kiongahq/pipeline-runner:dev
```

It registers the `pipeline-definition` and `training-pipeline` flows as
deployments named `kionga` and executes their runs. Optional limits:

| Variable | Default | Purpose |
| --- | --- | --- |
| `KIONGA_PIPELINE_NETWORK` | none | Docker network that step containers join |
| `KIONGA_PIPELINE_JOB_TIMEOUT_SECONDS` | `3600` | Step timeout when the step sets none (at most 24 hours) |
| `KIONGA_PIPELINE_MAX_PARALLEL` | `8` | Steps running at once in one run (at most `64`) |
| `KIONGA_PIPELINE_PIDS_LIMIT` | `256` | Process limit per step container (at most `4096`) |
| `KIONGA_PIPELINE_LOG_LIMIT_BYTES` | `65536` | Output tail kept on each step (at most 1 MiB) |
| `KIONGA_PIPELINE_LOG_STREAM_LIMIT_BYTES` | 5 MiB | Output streamed to the gateway per step (at most 100 MiB). Lines longer than 16 KiB are cut and marked `[line truncated]`; `\r` progress updates are separate lines |
| `KIONGA_PIPELINE_REPORT_DEADLINE_SECONDS` | `120` | How long a terminal step report is retried while the gateway fails (at most 3600) |
| `KIONGA_PIPELINE_REPORT_OUTBOX` | `~/.kionga/report-outbox` | Directory for terminal step reports not yet delivered. A run sends its own before each next report; those of ended runs are sent at startup and every minute. Empty disables it. Mount a volume here to keep reports across container re-creation; it must support file locks (`flock`) |
| `KIONGA_PIPELINE_PASSTHROUGH_ENV` | none | Comma-separated runner variables forwarded to every step container, for example `AWS_ACCESS_KEY_ID,AWS_SECRET_ACCESS_KEY` |

### Sign-in

When the gateway requires sign-in, set `KIONGA_TOKEN` on the runner to the
gateway's `KIONGA_INTERNAL_TOKEN`. A gateway without sign-in needs no token.

The runner checks the credential with the gateway at startup and again before the
first step of every run. If the gateway refuses it (HTTP 401 or 403), the runner
does not start, or the run stops before its first step, with a message that names
`KIONGA_TOKEN` and never shows its value. Such a run cannot tell Kionga that it
failed, because its reports are refused too: read the runner's log or the run in
Prefect.

If the token is refused later, during a run, the step in progress finishes and no
further step starts. The final step reports are kept in the outbox and sent once
the token is accepted, so set the right token and restart the runner. A gateway that does not answer is not a refusal. The runner waits about 5
seconds, starts anyway, and checks again before each run.

### Verify built-in training

For a gateway-submitted `training-pipeline`, set `MLFLOW_TRACKING_URI` on the
runner and give it access to the registry and artifact store, in addition to
the Prefect and gateway settings above. A run with a run ID also needs a
project ID. Missing settings fail validation. Without `MLFLOW_TRACKING_URI`
nothing is trained, and `register-model` is reported as skipped with the reason:
no model store is connected, so nothing was registered. An offline call without
a run ID can still compute metrics without registering a model.

Each step shows its result as the step's message, and in the gateway logs under
the run ID and source `runner`:

| Step | Result |
| --- | --- |
| `validate-data` | Rows, features, training and test split sizes, class balance |
| `train-model` | Fitted estimator, training rows, features and the fixed random state |
| `evaluate` | Accuracy and AUC on the test rows |
| `register-model` | Model version, gateway model ID and artifact URI |

The built-in flow uses no run parameters. If a run passes some, `validate-data`
lists the names it ignored, without their values.

Match the model ID and project in the registry before deploying.
A missing artifact or registered version fails the managed run. The runner
never substitutes a previous version. If the answer to the registration is lost
or replaced by a proxy error, the step fails and says that the registration is not
confirmed: check the Models page before running again. Log delivery is best effort, so
missing lines alone cannot establish whether training failed.

### Step credentials

Step containers run images named in pipeline definitions, so they do not inherit
the runner's credentials. Every step receives `KIONGA_RUN_ID`, `KIONGA_PROJECT_ID`,
`KIONGA_STEP_NAME`, `KIONGA_PARAMETERS`, `KIONGA_DEPENDENCY_OUTPUTS`, its own
`env` from the definition, and these connection settings when the runner has
them: `KIONGA_URL`, `MLFLOW_TRACKING_URI`, `MLFLOW_S3_ENDPOINT_URL` and
`S3_ENDPOINT`.

The runner's object-store keys (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`,
`AWS_SESSION_TOKEN`) reach a step only when it declares them in its own `env`, or
when an operator lists them in `KIONGA_PIPELINE_PASSTHROUGH_ENV`. The allowlist
applies to every step on the runner, so use it only on a trusted single-user
host and prefer keys scoped to the buckets steps need. `KIONGA_TOKEN`, the
platform's internal service token, is never forwarded, even when listed.

Before step output leaves the runner, every value that must not be stored is
replaced with `***`: in streamed log lines, the output tail, step messages and the
flow failure message. The masked values are the runner's credentials and the
values of step `env` variables whose names look secret (`*TOKEN*`, `*SECRET*`,
`*PASSWORD*`, `*_KEY`, `*_KEY_ID`, `*CREDENTIAL*`, `*PRIVATE*`). Values shorter
than 6 characters are not masked. Redaction matches exact values, so a step that
prints an encoded or transformed secret is not covered; keep secrets out of
output.

## Documentation

- Product documentation: [Pipelines](https://kiongahq.github.io/docs/guides/pipelines/)
- Engineering handbook: [Execution and serving](https://kiongahq.github.io/docs/engineering/components/execution/)
- How this repository is laid out: [ARCHITECTURE.md](ARCHITECTURE.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, the checks CI
runs and the commit conventions.

## License

[MIT](LICENCE) © Kionga contributors
