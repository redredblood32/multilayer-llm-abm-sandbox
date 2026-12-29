# Multilayer LLM–ABM Sandbox

[Installation](docs/installation.md) · [Worked example](docs/worked-example.md) · [User guides](#guides) · [Equations and code](#mathematical-implementation) · [Citation](#citation)

Build a population, connect its members and follow their decisions in your browser. The sandbox combines large language models (LLMs) with agent-based modelling (ABM). Each simulated person or household is an Agent. A language model generates each Agent’s responses.

The three apps run on your computer. You can use them without programming. This software accompanies [Arian Mashhady’s](https://orcid.org/0009-0003-3248-3131) MPhil thesis at Queensland University of Technology.

> **Try it without an API key.** After [installation](#get-started), describe 100 fictional households in the [bushfire example](docs/worked-example.md#step-1-describe-the-households). Stop at **Locked**. The next step can send text to an online provider and incur [charges](#before-you-spend-money).

## What you can do with it

| Stage | What you do | What you get |
|---|---|---|
| Pre-Simulation | Set target proportions, such as the share of households with a car. You can add responses for Agents to consider. Connect Agents in a network. | A population of Agents with profiles and connections. |
| Simulation | Set the questions, map, timing and who can talk to whom. Run the simulation. | A record of each decision and the messages Agents exchanged. |
| Reflection | Trace choices to the evidence Agents cite and group similar reasons into themes. | Spreadsheets of choices, themes and supporting evidence. |

Language models, API keys and study data are not included.

## Get started

On GitHub, select **Code → Download ZIP**. Connect to the internet for setup. Extract the whole download and keep the files together. Use a local drive outside cloud storage.

| Computer | Free space | Folder | Install | Start |
|---|---|---|---|---|
| Windows 11, x64 | At least 10 GB on NTFS | `Windows` | `Install.cmd` | `Start.cmd` |
| Mac with Apple silicon | At least 5 GB | `macOS` | `Install.command` | `Start.command` |

1. Open the folder for your computer.
2. Double-click the install file. Wait for "Installation complete. Double-click Start."
3. Press any key on Windows or Return on a Mac to close the installer.
4. Double-click the start file. The home page opens in your browser. Keep the start window open.
5. Select "Pre-Simulation". Profile Builder opens.

In Profile Builder, enter the [four example targets](docs/worked-example.md#step-1-describe-the-households) and select **Lock Optimizer Setup**. You can inspect the setup without running a model.

Next time, open the start file directly. For help, see [Installation](docs/installation.md#if-setup-stops).

## From a decision to its evidence

Could a household without a car leave after a bushfire warning? In this fictional example, the household mentions a neighbour’s offer of a lift. Reflection shows the words behind that explanation.

![Reflection highlights the neighbour’s offer of a lift in a simulated household’s answer.](docs/images/reflection/household-answer.png)

Use the [worked example](docs/worked-example.md) to check whether the offer reached the household before its decision. Each run can produce different messages and choices.

## Guides

| Guide | What you can do |
|---|---|
| [Installation](docs/installation.md) | Fix setup problems, find your data and close the apps. |
| [Worked example](docs/worked-example.md) | Check whether a neighbour’s offer of a lift helped a household leave. |
| [Profile Builder](presim/docs/user_manual/profile_builder.md) | Create a population. |
| [Pathway Builder](presim/docs/user_manual/pathway_builder.md) | Add possible responses, called pathways. This step is optional. |
| [Network Builder](presim/docs/user_manual/network_builder.md) | Prepare the population for Simulation, even if Agents have no connections. |
| [Simulation Engine](sim/docs/user_manual/simulation_engine.md) | Import a network, run a scenario and save decisions. |
| [Reflection Engine](docs/reflection.md) | Examine decisions and export spreadsheets. |
| [Architecture](docs/architecture.md) | See how the apps share data. |
| [Testing](docs/testing.md) | Run tests and check the package. |

## Mathematical implementation

These guides link the main equations in Arian Mashhady’s MPhil thesis, *A multilayer sandbox for designing LLM-driven agent-based simulations in the social sciences*, to the code that implements them.

| Equation guide | Topics |
|---|---|
| [Profile Builder](docs/thesis-mapping/profile_builder.md) | Population targets, sampling and profile selection |
| [Pathway Builder](docs/thesis-mapping/pathway_builder.md) | Variable groups, repetition and pathway depth |
| [Network Builder](docs/thesis-mapping/network_builder.md) | Encounters, stopping criteria and directed links |
| [Simulation Engine](docs/thesis-mapping/simulation_engine.md) | Turn allowances, decisions, communication and memory |
| [Reflection Engine](docs/thesis-mapping/reflection_engine.md) | Evidence, themes and comparisons between groups |

## Before you spend money

You can open the apps without an account. OpenAI and OpenRouter receive your text and may charge per request. Charges can start at "Review viability rules".

An API key gives the app access to your account. Treat it like a password. Keep keys and run data out of shared storage and the downloaded folder.

Local Ollama models have no provider fee. Models ending in `:cloud` or `-cloud` run online. If you use pathways, Simulation needs an OpenRouter key and sends text online even with a local model.

Closing a tab can leave a paid run going. Save your work and stop active runs before [closing the apps](docs/installation.md#close-the-apps).

## Citation

Please cite **Arian Mashhady**, *Multilayer LLM–ABM Sandbox*, the release year, the version you used and its GitHub release URL. If you use a development snapshot, record the full commit ID. See [CITATION.cff](CITATION.cff) for the author’s ORCID and software metadata.

## Testing and support

See the [testing guide](docs/testing.md) for installation checks and offline tests, and the [changelog](CHANGELOG.md) for changes and known limitations.

When reporting an issue, include your operating system, version or commit, the steps to reproduce it with fictional inputs, and what you expected and observed. Omit API keys, private paths, raw logs, participant information and research files.

## Third-party licence

The bundled D3 library has its own [licence](reflection_engine/emergence_mock/dashboard/components/flow_component/frontend/vendor/LICENSE).
