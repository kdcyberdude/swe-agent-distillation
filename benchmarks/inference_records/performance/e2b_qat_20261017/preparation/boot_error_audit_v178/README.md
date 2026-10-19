# Firmware error record surfaced after the reboot — V178

The external reboot at 2026-10-18 10:54 UTC surfaced one BERT record with
four sections. Linux explicitly labels it as records from the previous boot.
The immediately preceding boot's journal did not print a BERT error record.
The user confirmed this was a reboot only, with no hardware/settings changes.

| Recorded section | Location | Current device below the port |
| --- | --- | --- |
| Fatal PCIe Surprise Down, status0x20 | `e0:05.2`, bus`e3` | ASPEED AST1150 BMC bridge |
| Fatal PCIe Surprise Down, status0x20 | `00:05.1`, bus`03` | Intel X710 onboard Ethernet |
| Fatal PCIe Surprise Down, status0x20 | `20:03.1`, bus`22` | ASMedia USB4 bridge/controller hierarchy |
| Corrected memory error | Firmware locator`P0MF0`, address`0x6f03ac2c0` | Physical DIMM identity not independently established |

Neither NVMe root port (`20:03.2`/`20:03.3`) appears in this record. The three
listed ports are not the GPU riser links. This is additional platform evidence,
but it does not identify the PSU/splitter, prove a defective DIMM, or establish
the cause of the earlier NVMe outages.

The 48-byte BERT table and 1,012-byte error region were read and preserved
without modification. Each section has revision0x0300, validation bits0x02,
and a zero timestamp with the timestamp-valid bit clear. The payload therefore
cannot locate these events within the previous runtime or shutdown, or prove
the four events were simultaneous. Per the
[ACPI error-record format](https://uefi.org/specs/ACPI/6.5/18_Platform_Error_Interfaces.html),
timestamp validity matters, and even a valid timestamp identifies collection
time rather than necessarily the event time. `decoded_headers.json` records
the offsets, lengths, section types and validation bits. The section lengths
exactly consume the retained region. Block status is zero after the kernel
has processed the record; the section bytes remain present, as documented by
the [Linux BERT reader](https://github.com/torvalds/linux/blob/v6.8/drivers/acpi/apei/bert.c).

The prior journal records an orderly reboot and `/alex` unmount. The BMC SEL
adds a CPU temperature alarm at10:25:31UTC during the guarded original replay,
its deassertion at10:25:38, and a PCIe hardware-change entry at10:54:38. It does
not supply timestamps for the four BERT sections. Historical clock offsets
must not be applied uniformly across boots.

Current-boot SMART retains zero critical warnings/media errors on both SSDs,
unchanged unsafe-shutdown counters, and firmware8B2QJXD7 only on the affected
SSD. Those storage checks do not invalidate this independent firmware record.
See the current health files in [V177](../prefill_budget_v177/).

This audit is read-only: no error clearing, injection, PCIe reset, reboot,
BIOS change or GPU workload was performed. Sustained benchmark admission
remains blocked pending platform stability and thermal qualification.
