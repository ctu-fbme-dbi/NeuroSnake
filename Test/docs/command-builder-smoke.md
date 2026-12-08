# Browser-generator smoke checklist

1. Run `conda run -n neurosnake mkdocs serve -a 127.0.0.1:8000`.
2. Open `/command-builder/` in current Firefox and Chromium.
3. Confirm the local CPU preview uses the documented launcher and no real
   execution is the initial state.
4. Confirm every visible help button works by pointer, Enter, and Space and
   closes on a second activation.
5. Confirm edits to local settings update the command without changing values
   already entered in another field.
6. Confirm complete, dataset-overlay, and combo-overlay YAML modes validate
   required fields and generate parseable YAML.
7. Confirm CPU BedpostX and CPU ProbtrackX are the portable defaults and GPU
   selections are explicit.
8. Confirm multiline and single-line commands represent the same arguments.
9. Confirm copy/download actions return the displayed content and are disabled
   for invalid state.
10. Complete all controls by keyboard and confirm a visible focus indicator.
11. Repeat in light/dark themes and at narrow and wide viewport sizes.
12. Serve the built site under a path prefix and confirm JSON, module, and CSS
   requests resolve.
13. Confirm entered values do not appear in request URLs, cookies, local
   storage, or session storage.

Record browser versions and failures in the issue or pull request being
validated.
