import os
import math
import numpy as np
from collections import Counter


def load_corpus(corpus_dir):
    """
    Task 1.1 & 1.2: Load and parse all emails across part1-part10 once at startup.
    Returns an in-memory term-frequency matrix, binary labels, fold assignments, and vocabulary.
    
    Parameters:
        corpus_dir (str): Path to a specific Ling-Spam folder (e.g., '.../lemm_stop').
        
    Returns:
        X_tf (np.ndarray): Shape (num_docs, vocab_size) integer term-frequency matrix.
        y (np.ndarray): Shape (num_docs,) binary array (1 = Spam, 0 = Ham).
        folds (np.ndarray): Shape (num_docs,) fold numbers (1 to 10).
        vocab (list of str): List of unique tokens corresponding to columns of X_tf.
    """
    docs_tokens = []
    labels = []
    folds = []
    vocab_set = set()

    for fold_num in range(1, 11):
        part_dir = os.path.join(corpus_dir, f"part{fold_num}")
        if not os.path.isdir(part_dir):
            raise FileNotFoundError(f"Expected directory not found: {part_dir}")

        for filename in sorted(os.listdir(part_dir)):
            filepath = os.path.join(part_dir, filename)
            if not os.path.isfile(filepath):
                continue

            # Filenames starting with 'spmsg' are Spam (1); all others are Ham (0)
            is_spam = 1 if filename.startswith("spmsg") else 0

            with open(filepath, "r", encoding="latin-1") as f:
                content = f.read()

            # Ling-Spam files contain 'Subject: ...' on line 1 followed by the body.
            # Splitting on whitespace extracts all subject and body tokens cleanly.
            tokens = content.split()
            token_counts = Counter(tokens)

            docs_tokens.append(token_counts)
            labels.append(is_spam)
            folds.append(fold_num)
            vocab_set.update(token_counts.keys())

    vocab = sorted(vocab_set)
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}

    num_docs = len(docs_tokens)
    vocab_size = len(vocab)
    X_tf = np.zeros((num_docs, vocab_size), dtype=np.int32)

    for doc_idx, token_counts in enumerate(docs_tokens):
        for word, count in token_counts.items():
            X_tf[doc_idx, word_to_idx[word]] = count

    return X_tf, np.array(labels, dtype=np.int32), np.array(folds, dtype=np.int32), vocab


def compute_mutual_information(X_train_tf, y_train):
    """
    Task 1.3: Compute Binary Mutual Information MI(X; C) strictly on training data.
    X in {0, 1} (word presence), C in {0 (Ham), 1 (Spam)}.
    
    Returns:
        ranked_indices (np.ndarray): Column indices sorted in descending order of MI.
        mi_scores (np.ndarray): MI score for each column in X_train_tf.
    """
    N = float(len(y_train))
    if N == 0:
        return np.arange(X_train_tf.shape[1]), np.zeros(X_train_tf.shape[1])

    # Convert term frequencies to binary presence (1 if word appears >= 1 time, else 0)
    X_bin = (X_train_tf > 0).astype(np.int32)

    spam_mask = (y_train == 1)
    ham_mask = (y_train == 0)

    n_spam = np.sum(spam_mask)
    n_ham = np.sum(ham_mask)

    # Joint counts for each word across all columns simultaneously:
    # n11: word present (1), Spam (1)
    # n10: word present (1), Ham (0)
    # n01: word absent (0), Spam (1)
    # n00: word absent (0), Ham (0)
    n11 = np.sum(X_bin[spam_mask], axis=0)
    n10 = np.sum(X_bin[ham_mask], axis=0)
    n01 = n_spam - n11
    n00 = n_ham - n10

    # Marginal counts
    n1_ = n11 + n10  # word present
    n0_ = n01 + n00  # word absent
    n_1 = n_spam     # class Spam
    n_0 = n_ham      # class Ham

    mi_scores = np.zeros(X_train_tf.shape[1], dtype=np.float64)

    # Sum over x in {0, 1} and c in {0, 1}, skipping zero-count cells (0 * log2(0) = 0)
    cells = [
        (n11, n1_, n_1),
        (n10, n1_, n_0),
        (n01, n0_, n_1),
        (n00, n0_, n_0),
    ]

    for n_xc, n_x, n_c in cells:
        valid = (n_xc > 0) & (n_x > 0) & (n_c > 0)
        p_xc = n_xc[valid] / N
        p_x = n_x[valid] / N
        p_c = n_c / N
        mi_scores[valid] += p_xc * np.log2(p_xc / (p_x * p_c))

    # Sort descending by MI score
    ranked_indices = np.argsort(-mi_scores)
    return ranked_indices, mi_scores


def learn_naive_bayes_text(X_train_tf, y_train):
    """
    Task 2.1 & 2.2: Train Multinomial Naive Bayes from scratch with Laplace smoothing (alpha=1).
    
    Parameters:
        X_train_tf (np.ndarray): Training term-frequency matrix sliced to selected top N columns.
        y_train (np.ndarray): Binary training labels (1 = Spam, 0 = Ham).
        
    Returns:
        model (dict): Learned log-priors and Laplace-smoothed log-likelihoods.
    """
    num_docs, vocab_size = X_train_tf.shape

    spam_docs = X_train_tf[y_train == 1]
    ham_docs = X_train_tf[y_train == 0]

    # Class priors P(v_j) = |docs_j| / |Examples|
    p_spam = len(spam_docs) / float(num_docs)
    p_ham = len(ham_docs) / float(num_docs)

    log_prior_spam = math.log(p_spam) if p_spam > 0 else -float("inf")
    log_prior_ham = math.log(p_ham) if p_ham > 0 else -float("inf")

    # Word counts n_k in each class and total word positions n in each class
    word_counts_spam = np.sum(spam_docs, axis=0)
    word_counts_ham = np.sum(ham_docs, axis=0)

    total_words_spam = np.sum(word_counts_spam)
    total_words_ham = np.sum(word_counts_ham)

    # Laplace smoothing (alpha = 1): P(w_k | v_j) = (n_k + 1) / (n + |Vocabulary|)
    log_lik_spam = np.log((word_counts_spam + 1.0) / (total_words_spam + vocab_size))
    log_lik_ham = np.log((word_counts_ham + 1.0) / (total_words_ham + vocab_size))

    return {
        "log_prior_spam": log_prior_spam,
        "log_prior_ham": log_prior_ham,
        "log_lik_spam": log_lik_spam,
        "log_lik_ham": log_lik_ham,
    }


def classify_naive_bayes_text(X_test_tf, model, lam=1.0):
    """
    Task 2.3: Classify documents in log-space using cost threshold lambda.
    Predicts Spam (1) if log S(Spam) - log S(Ham) > ln(lambda), else Ham (0).
    
    Parameters:
        X_test_tf (np.ndarray): Test term-frequency matrix sliced to the same N columns.
        model (dict): Output dictionary from learn_naive_bayes_text.
        lam (float): Cost factor (e.g., 1, 9, or 99).
        
    Returns:
        y_pred (np.ndarray): Binary predictions (1 = Spam, 0 = Ham).
    """
    # log S(v_j) = log P(v_j) + sum_{w in Email} count(w, Email) * log P(w | v_j)
    log_score_spam = model["log_prior_spam"] + X_test_tf.dot(model["log_lik_spam"])
    log_score_ham = model["log_prior_ham"] + X_test_tf.dot(model["log_lik_ham"])

    threshold = math.log(lam)
    y_pred = ((log_score_spam - log_score_ham) > threshold).astype(np.int32)
    return y_pred


def compute_confusion_counts(y_true, y_pred):
    """Helper to tally TP, TN, FP, FN for a single fold or full set."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def evaluate_metrics(tp, tn, fp, fn, lam=1.0):
    """
    Task 3: Compute W_acc, Precision (P), Recall (R), and TCR_lambda from micro-averaged
    confusion counts across all 10 folds, handling zero-division edge cases cleanly.
    """
    # 1. Weighted Accuracy
    w_acc_denom = lam * (tn + fp) + (tp + fn)
    w_acc = (lam * tn + tp) / w_acc_denom if w_acc_denom > 0 else 0.0

    # 2. Spam Precision (N/A if TP + FP == 0) and Recall
    precision = (tp / float(tp + fp)) if (tp + fp) > 0 else "N/A"
    recall = (tp / float(tp + fn)) if (tp + fn) > 0 else 0.0

    # 3. Total Cost Ratio (inf if FP == 0 and FN == 0)
    tcr_denom = (lam * fp) + fn
    if tcr_denom == 0:
        tcr = float("inf") if (tp + fn) > 0 else 0.0
    else:
        tcr = (tp + fn) / float(tcr_denom)

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "W_acc": w_acc,
        "Precision": precision,
        "Recall": recall,
        "TCR": tcr,
    }


def compute_no_filter_baseline(y_true, lam=1.0):
    """
    Helper for Experiment 4 (Niki): Compute W_acc and TCR when every email enters the inbox
    (TP = 0, FP = 0, TN = all Ham, FN = all Spam).
    """
    tn = int(np.sum(y_true == 0))
    fn = int(np.sum(y_true == 1))
    return evaluate_metrics(tp=0, tn=tn, fp=0, fn=fn, lam=lam)
