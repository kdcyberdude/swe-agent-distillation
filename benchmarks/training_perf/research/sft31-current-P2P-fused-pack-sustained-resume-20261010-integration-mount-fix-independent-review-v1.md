The mount-fix V1 source review fails. Its preparation substitutes the raw ledger checkpoint identity into the training plan, which changes the protected `checkpoint_identity.scope` in addition to `stat[0]`. The actual earned MLP identity matches the frozen V2 training packet and differs from the ledger identity.

`validate_mount_transition(plan, earned["checkpoint_identity"])` will reject this real earned identity. The producer proof passed because it supplied ledger identity as an earned-identity surrogate. No GPU dispatch or payload read was needed to expose the error.

Preserve V1 as the failed control. V2 must bind training identity and ledger identity separately against their actual historical sources, changing only each device stat field and retaining the current strict runtime checks and fresh full-hash evidence. Historical numerical/training receipts remain valid within their original contracts.
