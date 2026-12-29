# Changelog

## Unreleased

This first distribution of *Multilayer LLM–ABM Sandbox* accompanies Arian Mashhady’s MPhil thesis at Queensland University of Technology.

### Included

- **Pre-Simulation** builds Agent profiles, optional response pathways and networks.
- **Simulation** runs scenarios and records decisions and messages.
- **Reflection** links responses to evidence and exports analysis workbooks.
- The [guides](README.md#guides) cover local installation, a fictional bushfire example and offline testing. The [equation guides](README.md#mathematical-implementation) connect the thesis methods to their implementation.

### Known limitations

- In some full Simulation test runs, a resumed run completed seven work units while the progress indicator showed six. One save and reload test also timed out during provider selection. Both checks have passed in isolation.
- Online providers receive submitted text and may charge per request. Offline tests do not exercise live provider responses. See [costs and privacy](README.md#before-you-spend-money).
