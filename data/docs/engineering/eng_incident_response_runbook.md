---
doc_id: eng_incident_response_runbook
title: Incident Response Runbook
department: Engineering
sensitivity: internal
allowed_roles: [engineer, exec]
last_updated: 2026-09-05
---
# Incident Response Runbook

## Severity levels

| Severity | Definition | Response |
| --- | --- | --- |
| SEV1 | Customer-facing outage or data loss | Page on-call within 5 minutes; status update every 30 minutes |
| SEV2 | Major feature degraded for many customers | Page on-call within 15 minutes; status update every 60 minutes |
| SEV3 | Minor issue with a workaround | Ticket in the next business day |

## Roles during an incident

Every SEV1 and SEV2 incident has an incident commander, who coordinates the response, and a communications lead, who updates the status page.

## After the incident

A blameless postmortem must be published within 5 business days of any SEV1 or SEV2 incident.
