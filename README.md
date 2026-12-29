# Multilayer LLM–ABM Sandbox

**Multilayer LLM–ABM Sandbox** is a tool for designing social simulations without writing code. It combines agent-based modelling (ABM) with large language models (LLMs) to study how individual decisions and interactions give rise to patterns across a population.

An agent can represent an individual, a household or an organisation. Researchers specify what each agent can observe, who it can contact and which actions it can take. Agents use language models to interpret information, exchange messages and choose how to respond as events unfold.

[How it works](#how-it-works) · [Installation](#installation) · [Tutorial](#tutorial) · [Guides](#guides) · [Equations](#mathematical-implementation) · [Thesis and citation](#thesis-and-citation)

## What makes the sandbox multilayer?

A **layer** organises agents and the relationships through which they can interact. Agents can belong to several layers. Directed links determine who can contact whom within and across them.

![Agents and their connections move from three separate layers onto a shared activation grid.](docs/images/readme/network-layers.gif)

*Three layers come together on the activation grid. Solid lines connect agents within a layer. Dashed lines connect agents across layers.*

The **Simulation Engine** lets researchers create parallel control and treatment conditions for the entire system or for selected layers. They can vary what agents observe, which actions they can take or how they interpret their circumstances while holding other conditions fixed.

## How it works

The sandbox has three applications. Each runs on your computer and opens in your browser.

| Stage | What the researcher specifies | What the system produces |
|---|---|---|
| **Pre-Simulation** | Population characteristics and target proportions, behavioural assumptions and rules for forming relationships | Synthetic profiles, optional behavioural pathways and networks connecting agents |
| **Simulation** | Events, timing, information access, tasks and the actions available at each decision point | A record of decisions, interactions and the information agents cite in their responses |
| **Reflection** | The decisions, groups and questions to examine | Themes linked to the passages that support them, with comparisons and spreadsheet exports |

### Making behavioural assumptions explicit

The **Profile Builder** constructs a synthetic population from target proportions for each characteristic. A numerical search proposes combinations of characteristics, and a language model checks them against the researcher’s constraints.

The optional **Pathway Builder** generates candidate behavioural pathways. Each pathway describes how several characteristics might jointly influence a decision. Researchers can inspect and vary these assumptions before the simulation.

![Pathway Builder highlights the profile facts and pathways used in successive answers.](docs/images/readme/behavioural-pathways.gif)

*Blue circles represent profile facts. Orange diamonds represent possible pathways. As the agent answers each question, green highlights show which facts and pathways it used.*

### Following decisions over time

The **Network Builder** establishes which agents can communicate. In the Simulation Engine, researchers use a visual canvas to define when events occur, who acts and how one interaction can lead to another. As conditions change, an agent may receive new information, encounter a different task or gain access to an action that was previously unavailable.

## Research applications

Researchers can compare how decisions vary across groups, over time and under different experimental conditions. They can also examine whether agents who made the same choice gave similar reasons.

The **Reflection Engine** groups the reasons agents give into themes. Among agents who made the same choice, it can flag those who drew on unusual sources of information. Researchers can follow each theme back to the relevant passages and develop hypotheses for further study. An agent’s account alone cannot establish what caused its decision or how a person would behave.

## Installation

On GitHub, select **Code → Download ZIP**. Extract the entire archive to a local drive outside cloud storage. You need an internet connection for installation.

| Platform | Free space | Folder | Install once | Start each time |
|---|---|---|---|---|
| [Windows 11, x64](docs/installation.md#windows) | At least 10 GB on NTFS | `Windows` | `Install.cmd` | `Start.cmd` |
| [Mac with Apple silicon](docs/installation.md#mac) | At least 5 GB | `macOS` | `Install.command` | `Start.command` |

Double-click the installer for your platform. Once installation finishes, double-click the start file. Keep the start window open while you work. The home page opens in your browser.

See the [installation guide](docs/installation.md) for setup help, storage locations and instructions for closing the applications.

### Before you spend money

You can install and open the applications without an API key. OpenAI and OpenRouter receive the text you send and may charge per request. Charges can begin when you select **Review viability rules** in Profile Builder.

You can use a downloaded model locally through Ollama. Models marked `:cloud` or `-cloud` operate online. If you include behavioural pathways, the Simulation Engine sends text to OpenRouter to search those pathways, even when the agent uses a local model. This requires an OpenRouter API key.

Keep API keys and project files out of shared storage. Closing a browser tab can leave a paid task active. Save your work and stop active tasks before [closing the applications](docs/installation.md#close-the-apps).

## Tutorial

Follow the [fictional bushfire tutorial](docs/worked-example.md) to build a population, connect households, introduce a warning and examine how households respond. You can complete the [first step](docs/worked-example.md#step-1-describe-the-households) without a model or API key. For the free exercise, stop when Profile Builder displays **Locked**.

## Guides

| Component | User guide |
|---|---|
| Profile Builder | [Construct a population from target proportions](presim/docs/user_manual/profile_builder.md) |
| Pathway Builder | [Specify how profile characteristics might shape a decision](presim/docs/user_manual/pathway_builder.md) |
| Network Builder | [Define relationships within and between groups](presim/docs/user_manual/network_builder.md) |
| Simulation Engine | [Design a scenario and configure agent interactions](sim/docs/user_manual/simulation_engine.md) |
| Reflection Engine | [Examine decisions, compare themes and export results](docs/reflection.md) |

The [system architecture guide](docs/architecture.md) explains how the applications exchange information and where each operation is implemented.

### Mathematical implementation

These guides connect the equations behind each component to the corresponding source code.

[Profile Builder](docs/thesis-mapping/profile_builder.md) · [Pathway Builder](docs/thesis-mapping/pathway_builder.md) · [Network Builder](docs/thesis-mapping/network_builder.md) · [Simulation Engine](docs/thesis-mapping/simulation_engine.md) · [Reflection Engine](docs/thesis-mapping/reflection_engine.md)

## Licence

The original software in this repository is licensed under the [MIT License](LICENSE). Copyright © 2026 Arian Mashhady.

Third-party components remain subject to their own licences.

### Third-party licence

The bundled D3 library has its own [licence](reflection_engine/emergence_mock/dashboard/components/flow_component/frontend/vendor/LICENSE).

## Thesis and citation

This repository provides the companion software for [Arian Mashhady](https://orcid.org/0009-0003-3248-3131)’s MPhil thesis at Queensland University of Technology.

Mashhady, A. (2026). *A multilayer sandbox for designing LLM-driven agent-based simulations in the social sciences* [Master of Philosophy thesis]. Queensland University of Technology.

Cite the thesis when discussing the modelling framework. If you use the sandbox in your research, also cite the version you used.

For *Multilayer LLM–ABM Sandbox* by Arian Mashhady, include the release year, version number and GitHub release URL. For a development snapshot, include the full commit ID. See [CITATION.cff](CITATION.cff) for the software metadata.
