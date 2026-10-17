"""Retain sampled behavior densities across shuffled B1 GSPO learner rows."""


class Recorder:
    """A no-op final logits processor retaining at most one vocabulary row.

    The next callback sees the action drawn from the preceding scores. The
    final action is available when generate returns. No extra random draw,
    score modification or full history of vocabulary tensors is introduced.
    """
    def __init__(self, torch, prompt_columns):
        self.torch, self.prompt_columns = torch, prompt_columns
        self.previous = self.normalizer = None
        self.columns = []

    def record(self, action):
        self.columns.append(self.previous.gather(1, action)-self.normalizer)
        self.previous = self.normalizer = None

    def __call__(self, input_ids, scores):
        if self.previous is not None:
            self.record(input_ids[:, -1:])
        self.previous = scores.detach().float().clone()
        self.normalizer = self.previous.logsumexp(-1, keepdim=True)
        return scores

    def finish(self, tokens):
        if self.previous is None:
            raise ValueError('Native generation bypassed the behavior recorder')
        self.record(tokens[:, -1:])
        if len(self.columns) != tokens.shape[1]-self.prompt_columns:
            raise ValueError('Every sampled action requires its native sampling scores')
        return self.torch.cat(self.columns, dim=1)


class Group:
    def __init__(self):
        self.rows = []

    def add(self, prompt, completion, logps):
        self.rows.append((prompt.detach().cpu().clone(), completion.detach().cpu().clone(),
                          logps.detach().cpu().clone()))

    def take(self, torch, prompt, completion, count):
        prompt, completion = prompt.detach().cpu(), completion[:count].detach().cpu()
        for index, (saved_prompt, saved_completion, logps) in enumerate(self.rows):
            if torch.equal(prompt, saved_prompt) and torch.equal(completion, saved_completion):
                self.rows.pop(index)
                if len(logps) != count or not bool(torch.isfinite(logps).all()):
                    raise ValueError('Valid sampled behavior probabilities must be finite and complete')
                return logps
        raise ValueError('Learner row does not match an unconsumed sampled response')
