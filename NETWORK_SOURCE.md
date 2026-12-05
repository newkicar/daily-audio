# AGPL network source requirement

The project candidate is marked `AGPL-3.0-only`. Section 13 applies when a modified version supports remote interaction over a computer network: the operator must prominently offer every remote user a free way to obtain the Corresponding Source for the running version from a network server, using a standard or customary copying method.

The current candidate is a local command-line tool. Its optional call to a user-configured summary API is an outbound request; that alone does not make the tool a service that remote users interact with. If the software is later modified and deployed as a network-facing service, its interface or service page must prominently link to the exact corresponding source for that deployed version at no charge.

This note summarizes Section 13; the full terms in [LICENSE](LICENSE) control. The final release README should describe the license and source location. Any network deployment should be reviewed against the exact architecture and version before release.
