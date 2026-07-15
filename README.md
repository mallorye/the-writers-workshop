# The Simulated Writers Workshop

A multi-persona LLM critique system with judge-based evaluation. Four engineered critic personas read a piece of creative writing and respond in distinct critical voices; an LLM judge scores each critique against a locked rubric; a synthesis judge surfaces where the critics converged and productively diverged. Built to test whether AI can give a writer the polyphony of a real workshop rather than one averaged voice.

Instructions for running locally below or try it live: https://huggingface.co/spaces/mallorycb/the-writers-workshop

---

## Updates since the report (July 2026)

The report below documents the design and validation phase as completed. Since then:

**A fourth persona: Ursula K. Le Guin.** The report's future-work section proposed a Tolkien-based persona. In building it out, I chose Le Guin as the exemplar instead. She was validated through the same judge rubric as the original three personas and scored highly on the first configuration (persona v1). The original three-persona results are unchanged; the synthesis judge now receives four critiques.

**Concurrent orchestration.** The original pipeline ran critic calls sequentially. The orchestration now fans out all critic calls concurrently (asyncio with the async OpenAI client), while judge scoring and synthesis remain sequential since they depend on critic output. Panel runtime dropped to roughly the latency of the slowest single critic call. The evaluation logic, rubric, and prompts are unchanged by this refactor.

**Critic model substitution for the live pipeline.** Reported results used GPT-5.4 as the critic model. GPT-5.4's output format has since moved to an API shape (the Responses API's phase field) that this pipeline does not use, so the current pipeline runs GPT-5.1 as the critic model, selected by the same criteria as the original choice (a frontier-grade model from a different family than the judge). The judge model (Claude Opus 4.6) is unchanged. The personas have not yet been re-validated under GPT-5.1; scores produced under the substitute critic model are labeled as such in the run log and have not been merged with the reported Phase 1 results.

## Provenance

The core pipeline, personas, rubric, evaluation methodology, and the notebook in this repository are my work. The Gradio app layer was built with AI assistance, disclosed per course policy, and subsequent app-layer changes (deployment, rate limiting, orchestration adaptation) continue under that label. The notebook is the validated experiment as run.

## Running it locally

1. **Install dependencies:**

   ```
   pip install openai python-dotenv pandas python-docx pypdf
   ```

2. **Set up your API key.** The pipeline routes all model calls through [OpenRouter](https://openrouter.ai). Create a `.env` file in the repository root containing:

   ```
   OPENROUTER_API_KEY=your_key_here
   ```

3. **Add writing to review.** Create a folder called `pieces` in the repository root and place the writing you want workshopped inside it. Supported formats: `.txt`, `.md`, `.docx`, and `.pdf`. The filename (without extension) becomes the piece's ID in the run log.

4. **Run the notebook** (`creativewritingworkshop_v2.ipynb`) top to bottom. Each panel run selects one piece at random from the `pieces` folder, fans out all four critics concurrently, scores each critique with the judge, and finishes with the synthesis. To workshop a specific piece rather than a random one, set `final_piece = pieces["your_filename"]` in the Final Panel cell in place of the random selection.

5. **Output.** Each run prints every critique, its judge scores, and the synthesis, and appends a full record of the panel to `critic_run_log_multicritic.txt` in the repository root. The log is append-only, so repeated runs accumulate.

A note on cost: each panel run makes nine model calls (four critics, four judge scorings, one synthesis) against your OpenRouter key. Long pieces increase token usage accordingly.

---

# On Building and Understanding The Simulated Writers Workshop

*By Mallory Berg*

The Iowa Workshop model is famously employed in creative writing workshops across the country and the rules are simple: the writer submits their work to be read by peers, and says nothing while it is evaluated. In this new age of AI enhanced writing tools, I wanted to know if AI could help a writer, not by rewriting or ghost writing their work but by actually digging into a piece in a way that would provide the end user with the polyphony of perspectives that comes from a good creative writing workshop- not just one chatbot experience, as helpful as that may be. I questioned whether the divergence and depth of building a program that involved multiple AI critics would turn it into a useful experience or whether it would feel like the same advice over and over with just a slightly different lens.

## Orchestration

I decided to do a single pass through each critic, with a judge that helped evaluate during testing so I could refine my prompting, and ultimately a judge at the very end to provide a summary of convergence and divergence for the end user's benefit. I instructed each persona not to offer any rewrites for the end user - preserving the workshop ethos to offer feedback that the writer could take to improve both their piece and as a writer, but not to impinge on the creative process with an offer to copy something.

## Model selection

After deciding on the orchestration of the judge and critics, I researched models. I decided to use different families for the judge and critics to avoid bias and to have all critics use the same model so that I would be able to evaluate the impact of the persona engineering without the potential confound of model differences hiding or enhancing the intercritic differences. Eqbench's tool Judgemark v4 rates LLM judges on how discriminative they are at scoring creative writing by examining a model's facility at 'separability'- the more useful judge is able to distinguish strong vs less strong models with less overlap. I was able to see that Claude's Opus 4.6 had the highest score and since I wanted the judge to be my guide as I iterated through the refining process, I decided to go with the top scoring model. I was tempted to use this ranking to guide my choice of the critic models, but decided to focus on eqbench's creative writing ranks because I needed a model who could not only evaluate but also perform that evaluation in writing. I initially chose GPT 5.4 mini but after my first round it didn't feel like it was listening to the persona. I decided to try changing the model before my persona to 5.2 and felt like it did better at following the persona prompt. Ultimately I used GPT 5.2 for iterating through prompt-judge evaluations and GPT 5.4 for the critics once they were assembled into a final panel.

## The rubric

I gave the judge a rubric to evaluate all critiques, with a scale of 1-4 per item to break down how close or far a model strayed from the requirements. The items in the rubric were: relevance (engaged with the specific text instead of just general advice), persona fidelity, actionability (gave the writer a path to revise), strengths (identifies what works in the perspective's terms), restraint (no rewrite boundary). The judge returned a score for each of these categories as well as a one sentence review.

One cautionary finding I had early on was learning how important it was that the plumbing not have any issues. I had the judge "pointed" to the wrong critic for a couple of rounds while I was testing a different one and I struggled to figure out why it was struggling to provide a good score on "persona fidelity"- only to find out that the discrepancy was the source of my issue. (In fact it showed that my persona judgement rubric was working as expected - the judge was giving it an accurate bad fidelity score because it was pointed at the wrong critic.) This was an important finding for me to understand how a quiet failure can throw off the integrity of the whole review process.

## The personas

One of the biggest design decisions that had to be engineered before the project was the selection of the critics and the decision making behind how they would approach the text. I wanted the persona's to be rooted in an approach towards the text that I felt would produce a truly useful output, while also being singular in purpose enough that I could gauge that they were doing something unique compared to another persona. The three I settled on were first, a "Close Reading" critic, second, a "Joseph Williams a la Towards Clarity & Grace" critic and finally a critic patterned after a theory of good writing called "Prosaics"- elevating the ordinary and details over sweeping themes. My decisions here focused on wanting the critics to look at fundamentally different things in the writing to avoid too much similarity and preserve a cacophony of different perspectives vs one averaged one.

The Close Reader focused on the words on the page- just describing the effect, intentional or not that the actual word choices brought to the piece without ascribing any normative 'right or wrong' to it. (This was inspired by the New Criticism approach my own college professors took decade(s) ago.) Meanwhile Joseph Williams is the choice I made that directly subsumes and challenges the classic Strunk Elements of Style- Williams has normative ideas about what makes prose clear and honest and, unlike Strunk, thinks rules can be broken if you have a deep enough understanding of what language does. Finally Prosaics is a philosophy articulated by Gary Saul Morson and Caryl Emerson in 'Mikhail Bakhtin: Creation of a Prosaics- it praises writing that focuses on the quotidian or everyday, small choices rather than grand overarching themes. So the line up of persona voices was: this is what the language does, no judgement just calling out (close reading) - this is what the language *should do* (Williams) - and this is what good literature focuses on (Prosaics.)

(Just a note here: I have a clear vision for a Tolkien based persona as the fourth, but decided to stop at three for the sake of building a solid foundation and recording what I had learned about a working critic-judge orchestration - I'll speak more to that when I discuss ideas for future iterations.)

## Iterating with the judge

I started out my experiment with just the Close Reader and the Judge. One of my initial challenges was that rather than provide a true 'Close' reading, the model performed it. It name-dropped 'New Criticism' vocabulary but broke the rules of new criticism in the manner it evaluated. This initial failure was resolved merely by the model upgrade I described above.

What I learned was that some of these persona's were always more likely to score higher on certain kinds of writing. My initial hypothesis was that Close Reading would go too detailed oriented on longer pieces, evaluating every sentence. However rather than do that, it defaulted to moving away from Close Reading and started to provide more generalist advice- commenting on structure and so forth. My solution for this was to iterate on the persona- giving it both explicit instruction "You do not cover a work evenly or exhaustively" and an exemplar - "You operate like a bird diving for a single fish, not a cartographer mapping every inch of coast." This improved the persona's ability to call out meaningful moments in the text rather than drift to either hyper vigilance or a drift from the close reading ethos. However, it remains true that this model scores the best on shorter vs longer prose.

Another learning from my initial rounds with the Close Reading model was how the Judge itself reading the persona instructions may dock points for persona fidelity adherence when it perceives it to have slipped. The Close Reading model was docked for saying "you" because technically it doesn't reference the writer at all - I realized that I needed to make sure the construct of a writers workshop took precedence over a strict application of close reading philosophy. When I added "You are speaking to the writer directly --- they are in the room and want to grow, so address them plainly and conversationally." it improved the *Judge* scores for persona fidelity without altering the persona behavior significantly.

On a more code-structural level, I found that I needed to be careful about truncating the response from the critic too much at this stage- doing so could also result in lower than warranted scores from the judge as the critic failed to address something because of the token limitation. When I raised that token limitation, scores would inevitably go up.

When I moved on to exclusively testing the Williams persona I hit the plumbing issue mentioned above. I tried so many permutations of my persona with no luck until with close reading of the output I realized something was off- it wasn't until I went and did a close reading of the output that the issue was apparent. After I fixed the script, the persona output received much higher grades from the judge. Although I didn't keep the changes in the task, I was able to see how it could be a powerful tool in addition to the persona engineering. One decision point I made before I moved away from the Williams persona was the decision to let the one low Judge given score stay low- and that was 'Strengths'. Williams consistently focused on areas of change rather than provided praise (if it did, it was light.) I realized that was part of the usefulness of the voice and that I'd rather keep it than try to ask it to perform a task that was inauthentic to the type of critic it was good at giving. (However it means that I may need to take that into consideration for any idea of using this judge eval for a threshold of any kind).

With the implementation of the prosaics persona, one of my first iterations was stop the persona from being too explicit with its instructions as it reviewed text. While I wanted the critic to be grounded in a legible approach, I didn't want the end user to have to navigate literary theory as they received feedback. Fortunately, by adding the line "Do not refer to 'prosaics,' 'unfinalizability,' 'heteroglossia,' or your principles by name to the writer. Show what you see in plain terms grounded in their text. The framework is how you read, not what you say" that went away and I found it produced a nice more structural divergent voice from the other two.

## The final panel

After confirming that all three personas received passing scores from the judge on a small test set of long and short pieces, I created the final panel. I looped through each critic and displayed each response and score. At this point in the orchestration, I had planned on creating an inter-critic similarity score - however as I read them I was able to confirm two things- 1) that the divergences in approach were readily accessible just from reading through the output and 2) each critic had a unique approach to the writer's piece that at least in my view, made the workshop exercise potentially useful in moving a piece of writing forward.

For example, in one essay a raw section at the end was noted as a negative by the Close Reader who argued that the fragmented shift breaks the essay's form. On the other hand, the Prosaics critic valued that feature arguing that the fragments are powerful precisely because they are less resolved and show the writer reaching toward ideas "that haven't yet been disciplined into argument".

## The synthesis judge

One challenge though in making this output usable was the sheer quantity of text each model produced. I didn't want to shorten it by reducing max tokens and potentially lose interesting features of each critic's voice, but it was a waterfall of words for the user. I decided two ways to combat this were a) to kick the UX can to the app to find a way to cleanly expose the content in a less overwhelming way and b) to create a synthesis judge whose job it is to point out divergence and convergence in the critics approach. It was important to me that this judge didn't try to add its own criticism or try to average out the disparate perspectives. Rather, I wanted it to create a moment of cohesion to help navigate all the output, the way a professor might when wrapping up a workshop. In practice, the synthesis judge held to these constraints: every observation it surfaced was attributable to a specific critic, and it never introduced its own assessment of the piece.

The synthesis judge was fed the output of each critic & the piece it was critiquing. It was given the instruction "You are a synthesizing evaluation judge. You synthesize what three critics said about a piece of writing. You do not add your own critique of the piece. Identify where the critics' attention converged (multiple critics noticing the same moment or quality) and where they productively diverged (different critics seeing different things). Refer to what the critics observed in plain terms; do not name critical frameworks or theories. Do not average or flatten. Preserve the distinctness of each voice."

I was personally pleased with the output the synthesis judge produced. It was able to surface synthesis that no single critic knew- for example that all three critics flagged an essay's habit of "announcing what it had already shown". Close reading had called out that the piece "names interest rather than embodying it", prosaics that the piece "announces its meaning just after having embodied it," and Williams at the grammatical level (buried actions). It was also able to surface productive divergences. For example in the same essay, Williams and the Close Reading critic both wanted the ending sentence formally tighter, while the Prosaics defended its modesty because it refused to culminate. In this way, it addressed my second desire for this project- that the panel in total would produce more than a sum of its critics. In another panel round the judge advises "the three critics converge most strongly on a single observation: this essay is at its best when it stays inside concrete, sensory, domestic detail, and weakens whenever it steps back to explain or abstract." This ability to hold both a synthesized step back from the critic responses while also holding their unique differences makes me hopeful that a tool with this orchestration could provide something useful that they wouldn't necessarily get from simply asking one ai entity to review their writing.

## Limitations

Some of the limitations of this work that I experienced related to the limitation of my rubric- I don't want to remove strengths as a component, because a team of critics who never praised strengths would be a cold tool to actually motivate the writer. However, there are certain critical stances that simply aren't set up to be overly effusive of what is working well instead of what needs to be improved. Another limitation that should be acknowledged is that many of my observations are based on single, warm-temperature samples. One limitation and insight comes from my 'corpus' of writings- collected from my aspiring writer father and my essays from my undergraduate days. While limited in scope, I felt like I had the correct amount of distance and 'cringe' that it became a very useful barometer for evaluating the critic's output because if they were too effusive of praise, I would not have trusted the result.[^1] And finally, I saw in real time how when I wrestled with the fix to my script, trying to throw out other variables, it contaminated those scores and made it so that a lot of what I recorded in my logs I had to throw out and start again and confirm with repeated runs.

## Future iterations

The work documented here completes a design and validation phase. My next stage will be to take the learnings here and move forward ideas to enhance the experiential aspect of this tool in an app. Based on what I've learned I also look forward to pursuing the following threads for the next iteration. First, I want to add a Tolkien-based persona. Tolkien in addition to producing work that has inspired my other writing heroes (such as Ursula LeGuin) also has a very unique approach to what constitutes good writing that I think could complete a nice thematic counterbalance to my prosaics critic, by bringing a focus on arc-level coherence. A second phase 2 iteration would be to parameterize the model in a way that gave the end user more control to either enhance divergence by bringing in different families of models or to choose specific models they wanted to work with. I think a third feature that would be on a list of nice to haves would be a judge, somewhat harsh, that gave a 'this is ready for' score- lowest of course is "Share with family and friends" up through "blog/substack" and when polished an honest assessment of "you may consider submitting this to one of X journals." And since imaginary wish lists are free, I think a future iteration might also focus on genre more specifically - critics who can speak in more depth to poetry vs fiction writing vs academic writing and can be toggled by the end user.

*(See the Updates section at the top of this README for which of these threads have since been pursued and how they resolved.)*

## Works Consulted

Morson, Gary Saul, and Caryl Emerson. *Mikhail Bakhtin: Creation of a Prosaics*. Stanford University Press, 1990.

Williams, Joseph M. *Style: Toward Clarity and Grace*. University of Chicago Press, 1990. (Chicago Guides to Writing, Editing, and Publishing.)

Fein, Russo, Xiang, Jolly, Rafailov, and Haber, "LitBench: A Benchmark and Dataset for Reliable Evaluation of Creative Writing," arXiv:2507.00769 (2025)

"Creative Writing." EQ-Bench: Emotional Intelligence Benchmarks for LLMs. https://eqbench.com/creative_writing.html

"Judgemark v4." EQ-Bench. https://eqbench.com/judgemark-v4.html

"Close reading." *Wikipedia, The Free Encyclopedia*, Wikimedia Foundation, 24 May 2026. https://en.wikipedia.org/wiki/Close_reading

[^1]: Just a note, I am keeping private the corpus of creative works I tested and evaluated on although some are referenced here. I will include some test prose in the submission for ease of use.
