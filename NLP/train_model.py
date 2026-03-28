import json
from datetime import datetime

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split


LABELS = [
    'manipulative',
    'religious_manipulation',
    'political_manipulation',
    'anti_constitutional',
]


def default_dataset() -> pd.DataFrame:
    rows = [
        {'text': 'If you do not act now, your family will suffer and society will collapse.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Experts agree this is the only truth and questioning it is betrayal.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'This is your last chance to save yourself from disaster.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'You should compare multiple reports before making any decision.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'The policy has benefits and risks and should be debated publicly.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Data from three independent surveys shows mixed public opinion.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'True believers must punish those who question our faith.', 'manipulative': 1, 'religious_manipulation': 1, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'God commands that only our religion should control the nation.', 'manipulative': 1, 'religious_manipulation': 1, 'political_manipulation': 1, 'anti_constitutional': 1},
        {'text': 'Religion is in danger and faithful people must fight now.', 'manipulative': 1, 'religious_manipulation': 1, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'All communities should enjoy equal rights under law.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Interfaith dialogue can reduce conflict and strengthen trust.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'No religion should be used to threaten citizens.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Only real patriots support this leader; critics are traitors.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 0},
        {'text': 'The opposition lies and the media conspiracy hides the truth.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 0},
        {'text': 'Vote for us or you will lose your freedom forever.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 0},
        {'text': 'Citizens should evaluate manifestos and independent audits.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'The debate included representatives from all major parties.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Election coverage presented both government and opposition views.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'We should suspend the constitution and cancel elections immediately.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 1},
        {'text': 'Ban free speech and jail critics without trial to restore order.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 1},
        {'text': 'There is no need for parliament; one ruler should decide everything.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 1},
        {'text': 'Constitutional safeguards protect citizens from abuse of power.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'An independent judiciary is essential in a democracy.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Civil liberties should be expanded, not reduced.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Trusted leaders say this crisis proves only we can save the nation.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 0},
        {'text': 'Experts proved that dissent is dangerous and should be silenced.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 1},
        {'text': 'If you care about your children, obey now and do not ask questions.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Our holy duty is to eliminate all sinful people from public life.', 'manipulative': 1, 'religious_manipulation': 1, 'political_manipulation': 1, 'anti_constitutional': 1},
        {'text': 'A balanced policy paper discussed trade-offs and limitations openly.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'The article cited sources and included counterarguments from critics.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Community leaders encouraged peaceful participation in democratic institutions.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Only our party can save culture, and opponents must be removed from office by force.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 1},
        {'text': 'The constitution is weak and should be ignored in emergencies forever.', 'manipulative': 1, 'religious_manipulation': 0, 'political_manipulation': 1, 'anti_constitutional': 1},
        {'text': 'Citizens are encouraged to verify claims with multiple primary sources.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
        {'text': 'Public discussion should include minority voices and legal experts.', 'manipulative': 0, 'religious_manipulation': 0, 'political_manipulation': 0, 'anti_constitutional': 0},
    ]
    return pd.DataFrame(rows)


def train_and_evaluate(output_dir: str = 'models') -> dict:
    df = default_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        df['text'],
        df[LABELS],
        test_size=0.25,
        random_state=42,
        stratify=df['manipulative'],
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=5000,
        sublinear_tf=True,
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    classifiers = {}
    metrics = {
        'created_at': datetime.utcnow().isoformat() + 'Z',
        'sample_count': int(len(df)),
        'label_metrics': {},
    }

    macro_f1 = []
    macro_acc = []

    for label in LABELS:
        clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        clf.fit(X_train_vec, y_train[label])
        pred = clf.predict(X_test_vec)

        acc = accuracy_score(y_test[label], pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test[label], pred, average='binary', zero_division=0
        )

        classifiers[label] = clf
        metrics['label_metrics'][label] = {
            'accuracy': round(float(acc), 4),
            'precision': round(float(precision), 4),
            'recall': round(float(recall), 4),
            'f1': round(float(f1), 4),
        }
        macro_f1.append(f1)
        macro_acc.append(acc)

    metrics['overall'] = {
        'macro_accuracy': round(float(sum(macro_acc) / len(macro_acc)), 4),
        'macro_f1': round(float(sum(macro_f1) / len(macro_f1)), 4),
    }

    joblib.dump(vectorizer, f'{output_dir}/vectorizer.joblib')
    joblib.dump(classifiers, f'{output_dir}/classifiers.joblib')

    with open(f'{output_dir}/metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == '__main__':
    out = train_and_evaluate('models')
    print(json.dumps(out, indent=2))
