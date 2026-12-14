---
doc_id: it_credential_rotation_runbook
title: Service Credential Rotation Runbook
department: IT
sensitivity: confidential
allowed_roles: [engineer]
last_updated: 2026-10-02
---
# Service Credential Rotation Runbook

## Rotation schedule

Service account credentials are rotated automatically every 90 days through the secrets manager. Credentials are rotated immediately if a leak is suspected.

## Break-glass access

The break-glass administrator account needs approval from two people from the on-call rota before use. Every use is reviewed in the next security meeting.
