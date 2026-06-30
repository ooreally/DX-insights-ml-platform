# Architecture

```mermaid
flowchart LR
  A["Synthetic GitHub/Jira/CI telemetry"] --> B["Raw CSV"]
  B --> C["Bronze: ingested events"]
  C --> D["Silver: validated clean telemetry"]
  D --> E["Gold: ML feature table"]
  E --> F["PR delay risk model"]
  E --> G["CI failure risk model"]
  F --> H["Scored DX events"]
  G --> H
  H --> I["HTML dashboard"]
  F --> J["Model evaluation, model card, governance checklist"]
  G --> J
```

## Design Notes

- The raw layer represents source extracts from engineering systems.
- The bronze layer preserves ingested events and adds ingestion metadata.
- The silver layer standardizes categorical values and validates required fields.
- The gold layer contains ML-ready features and target labels.
- Model artifacts are stored as JSON so they can be inspected without specialized tooling.
- The experiment registry stores run metadata in `experiments/latest.json`.
- The dashboard is generated as static HTML so the project has a visual artifact without requiring a web server.
