# fund-docs-agent

An AI engineering sandbox to demo retrieval with groundedness checks and full tracing, evals that expose misleading metrics, and confidence calibration.

You ask a question about [Artemis funds](https://www.artemisfunds.com/resources/literature/) in plain English, and an agent answers it from the funds' own documents: six annual reports and 43 key investor documents. It can only see them through a search tool, with six searches per question. Each answer gives the lines it used and the pages they're on, how confident the agent is and why. 

It's built to show three things that demos usually hide: 

- where each figure came from
- when a score makes the agent look better than it is
- how far to trust an answer. 
