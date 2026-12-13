import { spawn } from "node:child_process";

const args = process.argv.slice(2);
const option = (name, fallback) => {
  const inline = args.find((arg) => arg.startsWith(`${name}=`));
  if (inline) return inline.slice(name.length + 1);
  const value = args[args.indexOf(name) + 1];
  return args.includes(name) && value && !value.startsWith("--") ? value : fallback;
};

const host = option("--host", "0.0.0.0");
const port = option("--port", process.env.PORT || "7100");
const child = spawn("python3", [
  "-m", "mkdocs", "serve", "-f", "mkdocs.dev.yml", "-a", `${host}:${port}`,
], { stdio: "inherit" });

for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, () => child.kill(signal));
}
child.on("error", (error) => {
  console.error(error.message);
  process.exitCode = 1;
});
child.on("exit", (code, signal) => process.exit(code ?? (signal ? 1 : 0)));
