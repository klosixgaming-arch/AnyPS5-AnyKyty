# libSceSsl

## add Silent stubs

- [CRYPTO_uninitAsymmetricKey and VLONG_freeVlongQueue](../../../core/libs/prx/libSceSsl/Export.cpp) (libSceSsl) - both return 0 without reading arguments or mutating state, matching firmware 13.42 `libSceSsl.sprx` disassembly; asymmetric key handles and vlong queues are not modelled. Parameter signatures remain unverified and declarations take no parameters. Closes when: console execution confirms argument counts and whether any error state or cleanup side effect is observable.

# libSceLibreSsl

## add Silent stubs

- [SSLeay](../../../core/libs/prx/libSceLibreSsl/Export.cpp) (libSceLibreSsl) - returns constant `0x20000000` (`SSLEAY_VERSION_NUMBER` of LibreSSL 2.5.4), matching the PS5 firmware 13.40 console measurement rather than querying runtime build metadata. Closes when: runtime version behavior across firmware revisions is verified.
- [SSL_library_init, PKCS12_PBE_add and SSL_load_error_strings](../../../core/libs/prx/libSceLibreSsl/Export.cpp) (libSceLibreSsl) - `SSL_library_init` returns 1 and the other two return void without observable side effects; PKCS12 PBE setup is empty in LibreSSL 2.5.4 and error formatting outputs numeric codes without string tables, matching PS5 firmware 11.60 probe behavior. Closes when: TLS algorithm or error-string registries become observable through implemented callers.
- [CONF_modules_free, OPENSSL_add_all_algorithms_noconf and OPENSSL_load_builtin_modules](../../../core/libs/prx/libSceLibreSsl/Export.cpp) (libSceLibreSsl) - return void without populating or clearing registries; no exported lookup reads dynamic algorithm name tables and configuration file loading throws before parsing existing files. Closes when: configuration parsing or dynamic cipher/digest name lookup exposes those tables.
- [CRYPTO_num_locks](../../../core/libs/prx/libSceLibreSsl/Export.cpp) (libSceLibreSsl) - returns constant 41 (`CRYPTO_NUM_LOCKS` in LibreSSL 2.5.4); host synchronization uses native mutexes rather than guest locking callbacks. Closes when: compared with the console lock count across firmware versions.
- [ERR_free_strings](../../../core/libs/prx/libSceLibreSsl/ErrorQueue.cpp) (libSceLibreSsl) - returns void without freeing any table; error queues retain numeric codes only and never allocate error string tables, matching firmware 13.42 native behavior. Closes when: string tables are modelled and freed here.
- [ENGINE_cleanup, ENGINE_get_first and ENGINE_load_builtin_engines](../../../core/libs/prx/libSceLibreSsl/src/Engine.cpp) (libSceLibreSsl) - follow LibreSSL 2.5.4 with an empty built-in engine list (`ENGINE_get_first` returns null and cleanup/loader are no-ops); portable LibreSSL 2.5.4 compiles out built-in engines and no engine registration export exists here. Closes when: firmware built-in engines are verified or dynamic engines are modelled.
- [RAND_add, RAND_status and CRYPTO_set_mem_functions](../../../core/libs/prx/libSceLibreSsl/src/Runtime.cpp) (libSceLibreSsl) - match LibreSSL 2.5.4 `rand_lib.c` and `malloc-wrapper.c` contracts (`RAND_add` ignores caller entropy in favor of host OS entropy, `RAND_status` returns 1, and `CRYPTO_set_mem_functions` returns 0 without replacing allocation hooks). Closes when: compared with the console.

# libSceLibreSsl3

## add Silent stubs

- [ERR_load_crypto_strings](../../../core/libs/prx/libSceLibreSsl3/Export.cpp) (libSceLibreSsl3) - returns void without loading string tables; error formatting emits numeric-only strings matching firmware 13.42 native runs. Closes when: error-string tables are implemented or compared with a console.
- [ERR_load_X509_strings, ERR_load_PEM_strings and OpenSSL_add_all_digests](../../../core/libs/prx/libSceLibreSsl3/src/ErrorStringLoaders.cpp) (libSceLibreSsl3) - return void immediately, matching firmware 13.42 `libSceLibreSsl3.sprx` lone-`ret` disassembly; digest-by-name lookup uses a static table and error strings are unpopulated. Closes when: compared with console runtime execution.
- [ERR_load_ERR_strings](../../../core/libs/prx/libSceLibreSsl3/src/InventoryNames.cpp) (libSceLibreSsl3) - returns void without action because error-string lookup tables are not modelled in libSceLibreSsl3. Closes when: compared with the console.
- [ERR_lib_error_string, ERR_func_error_string and ERR_reason_error_string](../../../core/libs/prx/libSceLibreSsl3/src/ErrorStrings.cpp) (libSceLibreSsl3) - return null for every error code, matching firmware 13.42 `libSceLibreSsl3.sprx` native runs across all 917 table codes where string tables are stripped and no loader adds them. Closes when: compared with a console.
- [SSL_CTX_set_max_early_data, SSL_CTX_set_post_handshake_auth, SSL_process_quic_post_handshake and SSL_set_quic_use_legacy_codepoint](../../../core/libs/prx/libSceLibreSsl3/AdditionalExports.cpp) (libSceLibreSsl3) - match firmware 13.42 disassembly and LibreSSL 4.0.0 `ssl_lib.c` (`SSL_CTX_set_max_early_data` and `SSL_process_quic_post_handshake` return 1; the other two return void without touching context or connection structs); early data and QUIC remain unimplemented. Closes when: compared with a console and QUIC or early-data state is modelled.
