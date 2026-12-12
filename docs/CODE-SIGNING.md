# Code signing policy

Status: proposed; not yet enrolled with a trusted signing provider. Existing releases are unsigned.

## Project details for review

- Project: ZoraAITrainer, maintained by Zuzify.
- Source: https://github.com/taithedev/ZoraAITrainer
- License: MIT (see root LICENSE).
- Releases: https://github.com/taithedev/ZoraAITrainer/releases
- Build workflow: https://github.com/taithedev/ZoraAITrainer/blob/main/.github/workflows/build.yml
- Purpose: a local AI model training and inference console with a Go front end and a Python/PyTorch transformer backend.

## Release integrity

Build releases from the exact source commit using the public GitHub Actions workflow. Require successful tests before publishing. Publish SHA-256 checksums with the resulting artifacts. Review source and build scripts for security and privacy issues, and investigate reports of unexpected behavior before approving any release. Do not sign unrelated applications, third-party executables, or unreviewed builds.

## Proposed approval process

The repository maintainer is responsible for reviewing changes and approving signing requests, subject to the signing provider's enrollment and role requirements. Confirm multi-factor authentication, product/version metadata, privacy documentation, and all provider eligibility requirements before submitting a signing request. Do not claim a release is signed until its signature has been verified.

## Application

The proposed provider is SignPath Foundation: https://signpath.org/apply.html

The maintainer must submit the application and accept the provider's terms. Enrollment and signing are subject to independent review; approval is not guaranteed. The project still needs a complete security/privacy review and confirmation of role and metadata requirements. This document does not establish that the software is malware-free or that antivirus products will accept it.

After approval, configure the provider's official GitHub integration and required secrets, verify signed outputs, and update this policy and release pages with the actual provider and approval roles. Never publish credentials or private signing keys.
