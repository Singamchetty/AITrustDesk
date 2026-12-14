---
doc_id: eng_architecture_overview
title: Platform Architecture Overview
department: Engineering
sensitivity: internal
allowed_roles: [intern, engineer, exec]
last_updated: 2026-06-01
---
# Platform Architecture Overview

## Core services

The platform has three core services: the API gateway, the orders service and the billing service. Services communicate asynchronously through Kafka.

## Data stores

The orders and billing services each own a PostgreSQL 16 database. Redis is used for caching and rate limiting.

## Hosting

All services run on Kubernetes in two regions, us-east-1 and eu-west-1.
