# Security Policy

## Reporting a vulnerability

Please do not report security vulnerabilities through public issues, discussions or pull requests.

Report them privately through GitHub instead: open the affected repository, go to **Security**, then
**Report a vulnerability**. If you cannot use GitHub's private reporting, send an email to d.handy@uni-koeln.de.

Include as much information as you can: the affected version, the steps to reproduce, and the impact you expect.
We will respond as soon as we can.

## Scope

Examples of what counts as a security vulnerability:

* Code execution through a crafted input file, for example a raster, NetCDF, model or pickle file
* Writing or reading outside the intended directories, for example through manipulated paths
* Insecure downloads, for example without TLS verification or integrity checks
* A vulnerable dependency that can be exploited through our code

Wrong scientific results are not a security vulnerability. Report them as a bug in the issue tracker.

## Disclosure

We follow coordinated disclosure: the advisory is published together with the fix, once it is released. If you
agree, we credit you as the reporter in the advisory.

## Supported versions

Security fixes are made for the latest release of each repository only.
