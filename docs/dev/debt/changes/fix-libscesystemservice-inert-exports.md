# libSceSystemService

## add Functional

- [sceSystemServiceReportAbnormalTermination](../../../core/libs/prx/libSceSystemService/Export.cpp) (libSceSystemService) - refuses a non-null argument with `0x80A10003` (`SYSTEM_SERVICE_ERROR_PARAMETER`) without reading it, and terminates the process through `abort` for a null argument, matching [SharpProspero](https://github.com/SvenGDK/SharpProspero/blob/60977b29103452b9681ae10c7a9011d44965bf16/src/SharpProspero/Interop/SystemService/SystemService.cs#L194-L201).
