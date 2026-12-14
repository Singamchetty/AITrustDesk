---
doc_id: eng_deployment_process
title: Deployment Process
department: Engineering
sensitivity: internal
allowed_roles: [engineer, exec]
last_updated: 2026-07-30
---
# Deployment Process

## Deployment windows

Production deploys are allowed Monday to Thursday, 10:00 to 16:00 Pacific Time. No production deploys on Fridays or public holidays without an approved exception.

## Canary releases

Every release goes to a 5% canary for 30 minutes before full rollout. The release is promoted only if error rates stay within the service's SLO.

## Rollback

Roll back a bad release with the helixctl rollback command. Rollbacks do not need approval.
