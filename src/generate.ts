import { STARTING_QUESTIONS, type HfRepo } from "./constants.ts";
import { promisesQueue } from "./lib/utils.ts";
import { runSession } from "./single-session.ts";

const CONCURRENCY = Number(process.env.CONCURRENCY) || 3;
const SESSION_TIMEOUT_MS = Number(process.env.SESSION_TIMEOUT_MS) || 10 * 60 * 1000;

const AGENT_MODEL_ID = process.env.AGENT_MODEL_ID;
if (!AGENT_MODEL_ID) {
	throw new Error("AGENT_MODEL_ID is not set — provide the model ID (e.g. qwen/qwen3-8b).");
}

const USER_MODEL_ID = "qwen/qwen3-8b";

const REPOS: HfRepo[] = ["huggingface_hub", "transformers", "tokenizers"];

const QUESTIONS_PER_REPO = Number(process.env.QUESTIONS_PER_REPO) || 5;
const questions = STARTING_QUESTIONS.slice(0, QUESTIONS_PER_REPO);

type Task = { repo: HfRepo; question: string };
const tasks: Task[] = [];
for (const repo of REPOS) {
	for (const question of questions) {
		tasks.push({ repo, question });
	}
}

console.log(`\n=== Benchmark: ${AGENT_MODEL_ID} ===`);
console.log(`Repos: ${REPOS.join(", ")}`);
console.log(`Questions per repo: ${questions.length}`);
console.log(`Total sessions: ${tasks.length}`);
console.log(`Concurrency: ${CONCURRENCY}\n`);

function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
	return new Promise<T>((resolve, reject) => {
		const timer = setTimeout(() => {
			reject(new Error(`session timed out after ${Math.round(ms / 1000)}s`));
		}, ms);
		promise.then(
			(value) => {
				clearTimeout(timer);
				resolve(value);
			},
			(error) => {
				clearTimeout(timer);
				reject(error);
			},
		);
	});
}

let completed = 0;
let failed = 0;

await promisesQueue(
	tasks,
	async (task, index) => {
		const taskNumber = index + 1;
		console.log(`[${taskNumber}/${tasks.length}] ${task.repo}: "${task.question}"`);
		try {
			const sessionFile = await withTimeout(
				runSession({
					agentModelId: AGENT_MODEL_ID,
					userModelId: USER_MODEL_ID,
					repo: task.repo,
					startingPrompt: `${task.repo}: ${task.question}`,
				}),
				SESSION_TIMEOUT_MS,
			);
			completed++;
			console.log(`[${taskNumber}/${tasks.length}] ✓ ${sessionFile}`);
		} catch (error) {
			failed++;
			console.error(`[${taskNumber}/${tasks.length}] ✗ ${(error as Error).message}`);
		}
	},
	CONCURRENCY,
);

console.log(`\n=== Done ===`);
console.log(`Completed: ${completed}/${tasks.length}`);
console.log(`Failed: ${failed}/${tasks.length}`);

process.exit(0);
