---
tags:
  - git
time: 2025-09-10T18:07:00
---
git config --global user.name "Yunlei Dong"
git config --global user.email "Yunlei.Dong@metax-tech.com"

ssh-keygen -t rsa -b 4096 -C "Yunlei.Dong@metax-tech.com"


git clone "ssh://m01084@gerrit.metax-internal.com:29418/PDE/AI/sglang" && (cd "sglang" && mkdir -p `git rev-parse --git-dir`/hooks/ && curl -Lo `git rev-parse --git-dir`/hooks/commit-msg https://codereview.sh.metax-internal.com/tools/hooks/commit-msg && chmod +x `git rev-parse --git-dir`/hooks/commit-msg && cd `git rev-parse --git-dir` && git archive --format=tar --remote=ssh://codereview.sh.metax-internal.com:29418/external/git-repo stable hooks/prepare-commit-msg | tar xf - && cd - && chmod +x `git rev-parse --git-dir`/hooks/prepare-commit-msg)


### 强制覆盖本地分支

如果只需要让本地分支与远程分支完全一致，可以执行以下命令：

git fetch origin

git reset --hard origin/mx/dev-0.4.5

git reset --hard 会丢弃本地的修改和提交，使用时请确保不需要保留本地的更改。



##### 参考连接：

1. [Git：如何撤销已经提交的代码 - HaimaBlog - 博客园](https://www.cnblogs.com/haima/p/13365483.html)
2. [git fetch & pull详解 - Runner_Jack - 博客园](https://www.cnblogs.com/runnerjack/p/9342362.html)
3. [使用git怎么撤销本地(工作区)修改，暂存区修改，版本区(本地仓库)修改，以及远程仓库的提交_git撤销暂存区readme修改-CSDN博客](https://blog.csdn.net/lxzcaicai/article/details/104712128)

git push origin HEAD:refs/for/mx/dev-0.4.3