# Changelog

## [0.2.1](https://github.com/kiongahq/pipeline-runner/compare/v0.2.0...v0.2.1) (2026-12-18)


### Features

* **training:** log the model with a signature and an input example ([#47](https://github.com/kiongahq/pipeline-runner/issues/47)) ([c7a6689](https://github.com/kiongahq/pipeline-runner/commit/c7a668984efb75efd8a8022a406d4c754ff2733a))


### Fixes

* **training:** align MLflow 3.18.0 with serving and workbench images ([400b9de](https://github.com/kiongahq/pipeline-runner/commit/400b9deda67e9e7652a111bc93fb96c9c12ff0ad))
* **training:** report fitted model evidence and require a registered artifact for managed runs ([157217e](https://github.com/kiongahq/pipeline-runner/commit/157217e5b42535ff5c3aa42d2c4d61ad42993c3c))
* **training:** tie managed training output to the registered version ([d5a275f](https://github.com/kiongahq/pipeline-runner/commit/d5a275fef1ff76d75423808691ff7398582bcfdb))

## [0.2.0](https://github.com/kiongahq/pipeline-runner/compare/v0.1.0...v0.2.0) (2026-11-10)


### ⚠ BREAKING CHANGES

* environment variables, headers and resource names are renamed.

### Features

* **release:** add reviewed versions and consistent publication ([eda4aeb](https://github.com/kiongahq/pipeline-runner/commit/eda4aebb1532efac358e3b78c92191b826368362))
* **release:** standardize versions, changelogs and publication ([15e5099](https://github.com/kiongahq/pipeline-runner/commit/15e50997f79ca56881b19198a34445b3168ecbca))
* rename mlaiops to kionga ([#44](https://github.com/kiongahq/pipeline-runner/issues/44)) ([6ec4fb1](https://github.com/kiongahq/pipeline-runner/commit/6ec4fb1d9daf50a40d1f8937d462648f3b949980))


### Fixes

* P1 security and reliability fixes for step credentials, redaction, log buffering and step reports ([#40](https://github.com/kiongahq/pipeline-runner/issues/40)) ([0636fe3](https://github.com/kiongahq/pipeline-runner/commit/0636fe39af98c1689b961fa466106e84fef56304)), closes [#17](https://github.com/kiongahq/pipeline-runner/issues/17)
* **security:** align MLflow images on patched version 3.17.2 ([dbe044f](https://github.com/kiongahq/pipeline-runner/commit/dbe044f30b87e66425a9e6dae1cd900b954f2460))
* **security:** MLflow 3.16.1, Python 3.11 ([7324994](https://github.com/kiongahq/pipeline-runner/commit/73249942400a4d9cf0f7a9296247bb7b85e1509a))


### Documentation

* product README, CONTRIBUTING and ARCHITECTURE ([429ed2a](https://github.com/kiongahq/pipeline-runner/commit/429ed2afd51c9fde55899afedf70995d1030c1ed))
* **release:** align contributor publication instructions ([b83e563](https://github.com/kiongahq/pipeline-runner/commit/b83e5634002bacc7ca3ad85ee84346bb59bce758))
* **security:** clarify sole-maintainer release review ([3ef7458](https://github.com/kiongahq/pipeline-runner/commit/3ef74583516155fa87226209fc69591c76abc7f8))


### Maintenance

* ignore local tooling and secret files ([212e906](https://github.com/kiongahq/pipeline-runner/commit/212e9065b825b257b17c41ec752fcd023ceb3ce7))
* license repository under MIT ([182f01d](https://github.com/kiongahq/pipeline-runner/commit/182f01df7a5ce6ab73397bf2597f8fa7244d8773))

## Changelog

Reviewed release pull requests add versioned changes here.
Existing tags and releases remain available in [GitHub](https://github.com/kiongahq/pipeline-runner/releases).
