# Third-party notices

## Strata

The Ionex dashboard's information architecture and monitoring presentation are informed by the open-source Strata project:

- Repository: https://github.com/Niko1221/Strata
- Upstream UI references: `app/host/src/components/NativeMonitor.tsx`, `NativeModels.tsx`, `NativeSettings.tsx`, and `UsageDashboard.tsx`
- License: MIT (see https://github.com/Niko1221/Strata/blob/main/LICENSE)

Ionex uses an independently adapted React frontend for its Ollama/Kaggle API. Strata's native desktop components are not bundled because they depend on Strata's own host, store, and inference telemetry.
