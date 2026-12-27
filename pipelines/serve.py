"""Serve pipeline deployments to the Prefect server.

``python -m pipelines.serve`` registers every platform flow as a deployment
named ``kionga`` (the name the gateway resolves) and executes scheduled runs
in-process. This is the Compose pipeline-runner service.
"""

from __future__ import annotations

import threading

from prefect import serve

from .definition import pipeline_definition
from .report import GatewayCredentialError, check_gateway_credential, replay_outbox_forever
from .training import training_pipeline


def main() -> None:
    # A refusal now is one message at startup instead of one failed run after another.
    try:
        answered = check_gateway_credential()
    except GatewayCredentialError as error:
        raise SystemExit(f"The pipeline runner did not start. {error}") from None
    if not answered:
        print("Starting without Kionga's answer. KIONGA_TOKEN is checked again before each run.")
    # Terminal step reports not yet delivered; in the background so a gateway
    # outage never delays serving new runs.
    threading.Thread(target=replay_outbox_forever, args=(threading.Event(),),
                     name="report-outbox-replay", daemon=True).start()
    serve(
        training_pipeline.to_deployment(name="kionga"),
        pipeline_definition.to_deployment(name="kionga"),
    )


if __name__ == "__main__":
    main()
