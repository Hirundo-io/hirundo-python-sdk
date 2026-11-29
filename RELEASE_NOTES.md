# Release notes

## Unreleased

**Breaking change:** Use `DatasetType.FORGET`, `DatasetType.RETAIN`, and
`DatasetType.UTILITY` for per-role LLM unlearning token limits. They replace
`BIAS`, `UNBIAS`, and `NORMAL`; the serialized keys are now `forget`, `retain`,
and `utility`.

Upgrade the SDK and Platform together if you send per-role limits or list runs
that contain them. An older SDK can fail to list runs after Platform migrates
their saved limits. Scalar and omitted limits are unchanged.
