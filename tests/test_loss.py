import torch

from rmd.loss import ListwiseKLLoss


def test_listwise_kl_matches_hand_computed_value_without_temperature_scaling():
    torch.manual_seed(0)
    query = torch.nn.functional.normalize(torch.randn(2, 4), dim=1)
    docs = [torch.nn.functional.normalize(torch.randn(2, 4), dim=1) for _ in range(3)]
    teacher = torch.tensor([[3.0, 1.0, -1.0], [0.5, 2.0, 0.0]])
    loss = ListwiseKLLoss(None, similarity_fct=torch.nn.functional.cosine_similarity, student_temperature=0.05)
    got = loss.compute_loss_from_embeddings([query, *docs], teacher)

    student = torch.stack([torch.nn.functional.cosine_similarity(query, d) for d in docs], dim=1) / 0.05
    p = torch.softmax(teacher, dim=1)
    expected = (p * (p.log() - torch.log_softmax(student, dim=1))).sum(dim=1).mean()
    assert torch.allclose(got, expected, atol=1e-5)


def test_listwise_kl_is_zero_when_student_matches_teacher():
    query = torch.tensor([[1.0, 0.0]])
    docs = [torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])]
    # cosine scores 1 and 0; at temperature 0.5 they become logits 2 and 0, equal to the teacher's
    loss = ListwiseKLLoss(None, similarity_fct=torch.nn.functional.cosine_similarity, student_temperature=0.5)
    got = loss.compute_loss_from_embeddings([query, *docs], torch.tensor([[2.0, 0.0]]))
    assert abs(float(got)) < 1e-6
