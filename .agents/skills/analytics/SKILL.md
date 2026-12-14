---
name: analytics
description: Inspect or implement FuelOptiMine exploratory analysis, aggregations and sensor/supply event correlation in analytics/EDA. Use for analysis logic and output contracts, not model training or live operational data exploration.
paths: 'analytics/*'
---

# Analytics

Follow the [shared instructions](../../../AGENTS.md). Keep analysis-only
requests read-only; implementation requires an implementation request.

## When to Use

- Use this skill when 
- This skill is helpful for 

## Usage

Run the deployment script: `scripts/deploy.sh <environment>`

Where `<environment>` is either `staging` or `production`.

## Instructions

1. Identify the equipment, period, requested statistic and output consumer from
   the question and source, not from operational datasets.
2. Trace the applicable class's input columns, queries and returned structures.
   Distinguish measured fuel levels, supplied volume and derived consumption;
   verify units, null handling, temporal alignment and aggregation grain.
3. For authorized changes, preserve DataFrame conventions and return shapes.
   Account for sensor processing concurrency and memory before adding work.
4. Follow actual imports into `frontend/web/app/components/eda/` when the
   result is displayed. Do not assume every component is used by `app.py`.

## Validation

Prefer small synthetic frames for authorized logic tests; inspect import and
constructor side effects first because several analysis classes use database
utilities. Do not import them merely to validate assistant settings. Do not
assume a dedicated analytics test suite exists. Apply the shared Python check
when Python changes, and report live-data checks as unrun unless authorized.

Load `etlcore` for upstream normalization, `clickhouse` for stored column
semantics, or `frontend` for displayed results, only when affected. Return
source references, input/output grain and units, findings or changes, checks,
and unresolved interpretation questions.

## Result

