import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

MODEL_CFG = dict(
    feat_dim=2048,     # ResNet-101 layer4 channels
    embed_dim=512,     # word embedding size
    hidden_dim=512,    # LSTM hidden size
    attn_dim=512,      # attention MLP size (attention model only)
    dropout=0.5,       # before the output layer
    alpha_c=1.0,       # doubly stochastic attention weight (attention model only)
)


class Encoder(nn.Module):
    def __init__(self, fine_tune=False, weights="IMAGENET1K_V2"):
        super().__init__()
        resnet = torchvision.models.resnet101(weights=weights)
        # children: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc
        modules = list(resnet.children())[:-2]
        self.stem = nn.Sequential(*modules[:-1])   # conv1 ... layer3 (always frozen)
        self.layer4 = modules[-1]
        self.set_fine_tune(fine_tune)

    def set_fine_tune(self, on):
        self.fine_tune = on
        for p in self.stem.parameters():
            p.requires_grad = False
        for p in self.layer4.parameters():
            p.requires_grad = on

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():          # keep BatchNorm statistics frozen
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, images):            # [B, 3, H, W] -> [B, (H/32)*(W/32), 2048]
        with torch.no_grad():
            x = self.stem(images)
        with torch.set_grad_enabled(self.fine_tune and torch.is_grad_enabled()):
            x = self.layer4(x)
        return x.flatten(2).transpose(1, 2)


class SoftAttention(nn.Module):
    def __init__(self, feat_dim, hidden_dim, attn_dim):
        super().__init__()
        self.feat_proj = nn.Linear(feat_dim, attn_dim)     # W_a
        self.hidden_proj = nn.Linear(hidden_dim, attn_dim) # W_h
        self.score = nn.Linear(attn_dim, 1)                # w

    def project(self, feats):                 # [B, R, feat_dim] -> [B, R, attn_dim], once per image
        return self.feat_proj(feats)

    def forward(self, feats, feats_proj, h):  # h: [B, hidden_dim]
        e = self.score(torch.tanh(feats_proj + self.hidden_proj(h).unsqueeze(1))).squeeze(2)  # [B, R]
        alpha = e.softmax(dim=1)
        context = (feats * alpha.unsqueeze(2)).sum(dim=1)  # [B, feat_dim]
        return context, alpha


def reorder_state(state, idx):
    # Select / reorder the batch (beam) dimension of a state or memory tuple.
    return tuple(s[idx] for s in state)


class DecoderBase(nn.Module):
    has_attention = False

    def init_state(self, feats):
        raise NotImplementedError

    def step(self, words, state, memory):
        raise NotImplementedError

    def forward(self, feats, captions):
        # Teacher forcing. captions: [B, T] starting with <start>.
        # Returns logits [B, T-1, V] predicting captions[:, 1:], and alphas [B, T-1, R] (or None).
        state, memory = self.init_state(feats)
        inputs = captions[:, :-1]
        logits, alphas = [], []
        for t in range(inputs.size(1)):
            out, state, alpha = self.step(inputs[:, t], state, memory)
            logits.append(out)
            alphas.append(alpha)
        logits = torch.stack(logits, dim=1)
        alphas = torch.stack(alphas, dim=1) if self.has_attention else None
        return logits, alphas


class AttentionDecoder(DecoderBase):
    has_attention = True

    def __init__(self, vocab_size, feat_dim=2048, embed_dim=512, hidden_dim=512,
                 attn_dim=512, dropout=0.5, pad_idx=0, **_):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.attention = SoftAttention(feat_dim, hidden_dim, attn_dim)
        self.init_h = nn.Linear(feat_dim, hidden_dim)
        self.init_c = nn.Linear(feat_dim, hidden_dim)
        self.f_beta = nn.Linear(hidden_dim, feat_dim)      # gating scalar beta, one per channel
        self.lstm = nn.LSTMCell(embed_dim + feat_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def init_state(self, feats):              # feats: [B, R, feat_dim]
        mean = feats.mean(dim=1)
        state = (self.init_h(mean), self.init_c(mean))
        memory = (feats, self.attention.project(feats))
        return state, memory

    def step(self, words, state, memory):     # words: [B] previous token ids
        h, c = state
        feats, feats_proj = memory
        context, alpha = self.attention(feats, feats_proj, h)
        context = torch.sigmoid(self.f_beta(h)) * context
        h, c = self.lstm(torch.cat([self.embed(words), context], dim=1), (h, c))
        return self.fc(self.dropout(h)), (h, c), alpha


class BaselineDecoder(DecoderBase):
    has_attention = False

    def __init__(self, vocab_size, feat_dim=2048, embed_dim=512, hidden_dim=512,
                 dropout=0.5, pad_idx=0, **_):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.img_proj = nn.Linear(feat_dim, embed_dim)
        self.lstm = nn.LSTMCell(embed_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def init_state(self, feats):
        # Image fed once, as the input of an extra step before <start>.
        mean = feats.mean(dim=1)                          # [B, feat_dim]: the averaged image vector
        zeros = mean.new_zeros(mean.size(0), self.hidden_dim)
        h, c = self.lstm(self.img_proj(mean), (zeros, zeros))
        return (h, c), ()                                 # no memory: the image is never seen again

    def step(self, words, state, memory):
        h, c = self.lstm(self.embed(words), state)
        return self.fc(self.dropout(h)), (h, c), None


DECODERS = {"attention": AttentionDecoder, "baseline": BaselineDecoder}


class Captioner(nn.Module):
    def __init__(self, decoder, encoder=None):
        super().__init__()
        self.decoder = decoder
        self.encoder = encoder

    @property
    def has_attention(self):
        return self.decoder.has_attention

    def attach_encoder(self, fine_tune=True, weights="IMAGENET1K_V2"):
        dev = next(self.decoder.parameters()).device
        self.encoder = Encoder(fine_tune=fine_tune, weights=weights).to(dev)
        return self.encoder

    def encode(self, x):
        if x.dim() == 3:                       # cached features [B, 196, 2048]
            return x
        assert self.encoder is not None, "got images but no encoder; call attach_encoder() first"
        return self.encoder(x)

    def forward(self, x, captions):
        return self.decoder(self.encode(x), captions)


def build_model(kind, vocab_size, pad_idx=0, cfg=MODEL_CFG):
    return Captioner(DECODERS[kind](vocab_size, pad_idx=pad_idx, **cfg))


def caption_loss(model, x, captions, lengths, pad_idx=0, alpha_c=MODEL_CFG["alpha_c"]):
    T = int(lengths.max())
    captions = captions[:, :T]
    logits, alphas = model(x, captions)
    targets = captions[:, 1:]
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                         ignore_index=pad_idx)
    loss = ce
    if alphas is not None and alpha_c > 0:
        mask = (targets != pad_idx).unsqueeze(2).float()      # [B, T-1, 1]
        attn_total = (alphas.float() * mask).sum(dim=1)       # [B, R]
        loss = loss + alpha_c * ((1.0 - attn_total) ** 2).mean()
    return loss, ce
