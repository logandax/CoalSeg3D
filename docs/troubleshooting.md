# Troubleshooting

For a digest failure obtain a clean release attachment. For inconsistent shared tensors check the checkpoint architecture. For memory failures reduce inference batch_size and check full grid memory. Missing physical scores require spacing. Resume from the last successful validation checkpoint after correcting I/O failures. A nonfinite gradient raises an exception before the update. Inspect input intensities and labels before retrying.
