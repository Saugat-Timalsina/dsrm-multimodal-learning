# From framework design to implementation

Phase 4E is the design stage of the project. [Offline Contracts v0.3](../) is the software version that implements part of that design.

The design separates evidence acquisition, compatibility checks, representation and later decisions. The release implements the offline portion shown below.

```mermaid
flowchart LR
  S[Synthetic columns or records] --> A[Adapter]
  A --> V[Identity and validity]
  V --> T[Time mapping and window support]
  T --> M[Complete window mean]
  M --> F[Ordered assembly]
  F --> B[Bundle and lineage]
  V --> X[Reject or abstain]
  T --> X
  F --> X
  R[Frozen archive] --> I[Restricted inspection]
```

| Requirement | Implementation and observable boundary |
|---|---|
| Explicit interfaces | [Schemas](../spec/schemas_v2.json) and [contracts](../offline_contracts/contracts.py) validate closed records, return immutable snapshots and hash canonical content. |
| Separate source domains | [Adapters](../offline_contracts/adapters.py) normalize synthetic columns or records. `read_archive(workspace_root)` expects `Phase6_ML/inputs/frozen` beneath an authorized root. It checks the historical manifest and preserves CSV tokens for restricted inspection. |
| Validity | [Gates](../offline_contracts/gates.py) retain observed, invalid and unknown states. Nominal time support alone does not establish physical synchronization. |
| Timing | Rational affine mapping acts on seconds. Membership considers uncertainty at both half-open boundaries. Cross-product assembly requires supplied bounds within the configured tolerance. No real-device tolerance is established. |
| Representation | [Mean](../offline_contracts/features.py) requires complete nominal coverage, observed values and units. Only synthetic arithmetic means are implemented here. The empirical extraction pipeline is separate. |
| Fusion and evidence | [Assembly](../offline_contracts/fusion.py) accepts batches or validated blocks, checks identity and permissions, and preserves requested order, block boundaries and audit lineage. [Tests](../tests/test_runtime.py) exercise both entry points. |
| Educational response | Decision policy, interventions and outcome evaluation remain research objectives. |

```mermaid
flowchart TD
  P[Policy and configuration] --> H[Content identities]
  W[Window and observations] --> H
  H --> L[Feature block lineage]
  L --> U[Ordered bundle audit]
  E[Example evidence file] --> G[Reference registry]
  G --> C[Integrity check]
  C --> L
```

A matching digest checks content identity under the supplied reference. It cannot establish sensor truth, consent, learning or authorship.
